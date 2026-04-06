import mlx.core as mx
import numpy as np  
import ctypes 
import struct
import os
import sys
from PIL import Image

# Apple Neural Engine Intermediate Language Header
MIL_HDR = ('program(1.3)\n'
           '[buildInfo = dict<string, string>({'
           '{"coremlc-component-MIL", "3510.2.1"}, '
           '{"coremlc-version", "3505.4.1"}, '
           '{"coremltools-component-milinternal", ""}, '
           '{"coremltools-version", "9.0"}})]\n{\n')

def make_nca_mil(c: int, h: int, w: int) -> str:
    """
    MIL graph for one step of a Convolutional Cellular Automaton.
    Input fp32, internal computation fp16, output fp32.
    """
    m = MIL_HDR
    m += f'    func main<ios18>(tensor<fp32, [1, {c}, {h}, {w}]> current_state) {{\n'
    m +=  '        string to_fp16 = const()[name = string("to_fp16"), val = string("fp16")];\n'
    m += f'        tensor<fp16, [1, {c}, {h}, {w}]> state16 = cast(dtype = to_fp16, x = current_state)[name = string("cast_in")];\n'
    m +=  '        tensor<int32, [4]> c_pad = const()[name = string("c_pad"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n'
    m +=  '        string c_pad_type = const()[name = string("c_pad_type"), val = string("custom")];\n'
    m +=  '        tensor<int32, [2]> c_strides = const()[name = string("c_strides"), val = tensor<int32, [2]>([1, 1])];\n'
    m +=  '        tensor<int32, [2]> c_dilations = const()[name = string("c_dilations"), val = tensor<int32, [2]>([1, 1])];\n'
    m +=  '        int32 c_groups = const()[name = string("c_groups"), val = int32(1)];\n'
    m += f'        tensor<fp16, [{c}, {c}, 3, 3]> rules = const()[name = string("rules"), val = tensor<fp16, [{c}, {c}, 3, 3]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)))];\n'
    m += f'        tensor<fp16, [1, {c}, {h}, {w}]> neighbor_count = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = rules, x = state16)[name = string("conv_count")];\n'
    m +=  '        string to_fp32 = const()[name = string("to_fp32"), val = string("fp32")];\n'
    m += f'        tensor<fp32, [1, {c}, {h}, {w}]> next_state = cast(dtype = to_fp32, x = neighbor_count)[name = string("cast_out")];\n'
    m +=  "    } -> (next_state);\n}\n"
    return m

def build_weight_blob(W_fp32: np.ndarray) -> bytes:
    """
    Build ANE weight blob: 128-byte proprietary header + fp16 weights.
    Kept as numpy: requires fp16 binary packing via struct, numpy is ideal here.
    """
    fp16  = W_fp32.flatten().astype(np.float16)
    wsize = fp16.nbytes
    buf   = bytearray(128 + wsize)
    buf[0] = 0x01
    buf[4] = 0x02
    buf[64] = 0xEF; buf[65] = 0xBE; buf[66] = 0xAD; buf[67] = 0xDE
    buf[68] = 0x01
    struct.pack_into('<I', buf, 72, wsize)
    struct.pack_into('<I', buf, 80, 128)
    buf[128:128+wsize] = fp16.tobytes()
    return bytes(buf)


class ANEBridge:
    def __init__(self, bridge_path="./bridge/libane_bridge.dylib"):
        try:
            self.ane = ctypes.CDLL(bridge_path)
        except OSError:
            print(f"Could not load {bridge_path}. Did you run 'make' in bridge/?")
            sys.exit(1)

        self.ane.ane_bridge_init.restype = ctypes.c_int
        self.ane.ane_bridge_init.argtypes = []
        self.ane.ane_bridge_compile.restype = ctypes.c_void_p
        self.ane.ane_bridge_compile.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)
        ]
        self.ane.ane_bridge_eval.restype = ctypes.c_bool
        self.ane.ane_bridge_eval.argtypes = [ctypes.c_void_p]
        self.ane.ane_bridge_write_input.restype = None
        self.ane.ane_bridge_write_input.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        self.ane.ane_bridge_read_output.restype = None
        self.ane.ane_bridge_read_output.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]

        if self.ane.ane_bridge_init() != 0:
            print("Failed to initialize ANE bridge.")
            sys.exit(1)

    def compile_model(self, mil_string: str, weight_blob: bytes, input_bytes: int, output_bytes: int):
        mil_bytes = mil_string.encode('utf-8')
        in_sizes  = (ctypes.c_size_t * 1)(input_bytes)
        out_sizes = (ctypes.c_size_t * 1)(output_bytes)
        blob_arr  = (ctypes.c_uint8 * len(weight_blob)).from_buffer_copy(weight_blob)
        kernel_ptr = self.ane.ane_bridge_compile(
            mil_bytes, len(mil_bytes), blob_arr, len(weight_blob), 1, in_sizes, 1, out_sizes)
        if not kernel_ptr:
            print("Failed to compile ANE kernel!")
            sys.exit(1)
        return kernel_ptr

    def evaluate(self, kernel_ptr, p_in, p_out, in_bytes, out_bytes):
        self.ane.ane_bridge_write_input(kernel_ptr, 0, p_in, in_bytes)
        if not self.ane.ane_bridge_eval(kernel_ptr):
            return False
        self.ane.ane_bridge_read_output(kernel_ptr, 0, p_out, out_bytes)
        return True


def _to_pil_gray(mx_arr_2d: mx.array) -> Image.Image:
    """Convert a 2-D MLX float array [H, W] to an 8-bit PIL grayscale image."""
    mx.eval(mx_arr_2d)
    return Image.fromarray(np.asarray(mx_arr_2d * 255).astype(np.uint8), mode="L")


def run_simulation(grid_size=128, steps=100, output_file="ane_simulation.gif"):
    c, h, w = 1, grid_size, grid_size

    # ─── EXPERIMENT KNOB 1: Physics Rules (weights) ───────────────────────────
    # This 3x3 kernel defines how each cell updates based on its neighbors.
    # Each value is the weight given to that neighbor position:
    #   [top-left,  top,  top-right]
    #   [left,    center,    right ]
    #   [bot-left, bot,  bot-right ]
    # The ANE applies this to every cell simultaneously each frame.
    #
    # Current: Heat Diffusion — energy spreads evenly to all neighbors.
    # Try: wave  → [[ 0, .25, 0], [.25, 0, .25], [0, .25, 0]]
    # Try: sharp → [[ 0, -1,  0], [-1,  5, -1],  [0, -1,  0]]
    # Try: blur  → [[.0625,.125,.0625],[.125,.25,.125],[.0625,.125,.0625]]
    weights_np = np.array([[[[0.1, 0.1, 0.1], [0.1, 0.2, 0.1], [0.1, 0.1, 0.1]]]], dtype=np.float32)

    bridge     = ANEBridge()
    blob       = build_weight_blob(weights_np)
    mil_string = make_nca_mil(c, h, w)

    print("[1] Compiling MIL graph on ANE... (this may take 5-15 seconds on the first run)")
    in_bytes = out_bytes = c * h * w * 4
    kernel_ptr = bridge.compile_model(mil_string, blob, in_bytes, out_bytes)
    print("Compilation successful.")

    # ─── EXPERIMENT KNOB 2: Initial Condition ─────────────────────────────────
    # state shape is [1, channels, height, width]. Examples:
    #   Full row:     state_np[0, 0, h//2, :] = 1.0
    #   Corners:      state_np[0, 0, ::h-1, ::w-1] = 1.0
    #   Random noise: state_np = np.random.rand(1, c, h, w).astype(np.float32)
    #
    # Current: a 24x24 square in the center.
    state_np = np.zeros((1, c, h, w), dtype=np.float32)
    state_np[0, 0, h//2-12:h//2+12, w//2-12:w//2+12] = 1.0
    state = mx.array(state_np)

    # numpy output buffer — ANE writes here, then we read into MLX
    out_buf = np.zeros((1, c, h, w), dtype=np.float32)
    frames  = []

    print(f"[2] Running {steps} frames of simulation entirely on ANE...")
    for frame in range(steps):
        mx.eval(state)
        ok = bridge.evaluate(kernel_ptr,
                             np.asarray(state).ctypes.data,
                             out_buf.ctypes.data,
                             in_bytes, out_bytes)
        if not ok:
            print(f"ANE execution failed at frame {frame}!")
            break

        state = mx.array(out_buf)

        frames.append(_to_pil_gray(mx.clip(state[0, 0], 0, 1)).convert("RGB"))

        if frame % 20 == 0:
            mx.eval(state)
            s = np.asarray(state)
            s[0, 0, h//2-12:h//2+12, w//2-12:w//2+12] = 1.0
            state = mx.array(s)

    frames[0].save(output_file, save_all=True, append_images=frames[1:], optimize=False, duration=33, loop=0)
    print(f"Done! Saved simulation to {output_file}")
    os.system(f"open {output_file}")


def run_reaction_diffusion(grid_size=128, steps=4000, frames_out=150, output_file="reaction_diffusion.gif"):
    """
    Gray-Scott reaction-diffusion on ANE.
    Two chemicals A and B compete: A feeds B, B kills A.
    Their interaction produces Turing patterns (stripes, spots, coral).

    Work split:
      ANE → Laplacian convolution (spatial diffusion) for both channels at once
      MLX → reaction terms (A*B², feed, kill) — runs on Metal/CPU via MLX

    PATTERN PRESETS — change f and k:
      Coral/mitosis : f=0.0545, k=0.062  ← default
      Leopard spots : f=0.035,  k=0.065
      Zebra stripes : f=0.055,  k=0.062
      Holes/bubbles : f=0.039,  k=0.058
    """
    # ─── EXPERIMENT KNOB 1: Feed/Kill rates ───────────────────────────────────
    f  = 0.0545
    k  = 0.062
    Da = 1.0
    Db = 0.5

    c, h, w = 2, grid_size, grid_size

    laplacian  = np.array([[0.05, 0.20, 0.05],
                            [0.20, -1.0, 0.20],
                            [0.05, 0.20, 0.05]], dtype=np.float32)
    weights_np = np.zeros((2, 2, 3, 3), dtype=np.float32)
    weights_np[0, 0] = Da * laplacian
    weights_np[1, 1] = Db * laplacian

    bridge     = ANEBridge()
    blob       = build_weight_blob(weights_np)
    mil_string = make_nca_mil(c, h, w)

    print("[1] Compiling 2-channel diffusion kernel on ANE...")
    in_bytes = out_bytes = c * h * w * 4
    kernel_ptr = bridge.compile_model(mil_string, blob, in_bytes, out_bytes)
    print("    Compilation done.")

    # ─── EXPERIMENT KNOB 2: Initial condition ─────────────────────────────────
    # A fills the grid; B is seeded in random patches — patterns nucleate there.
    # Try: single center seed → state_np[0, 1, h//2-4:h//2+4, w//2-4:w//2+4] = 1.0
    state_np = np.zeros((1, c, h, w), dtype=np.float32)
    state_np[0, 0] = 1.0                           # A = 1.0 everywhere

    rng = np.random.default_rng(42)                # numpy RNG just for patch positions
    for _ in range(20):
        cy = int(rng.integers(h // 4, 3 * h // 4))
        cx = int(rng.integers(w // 4, 3 * w // 4))
        r  = int(rng.integers(3, 8))
        state_np[0, 1, cy-r:cy+r, cx-r:cx+r] = 1.0
        state_np[0, 0, cy-r:cy+r, cx-r:cx+r] = 0.0
    state = mx.array(state_np)

    out_buf    = np.zeros((1, c, h, w), dtype=np.float32)
    frames     = []
    save_every = max(1, steps // frames_out)

    print(f"[2] Running {steps} steps ({frames_out} frames)...")
    for step in range(steps):
        # ANE: compute Da*∇²A and Db*∇²B simultaneously
        mx.eval(state)
        bridge.evaluate(kernel_ptr,
                        np.asarray(state).ctypes.data,
                        out_buf.ctypes.data,
                        in_bytes, out_bytes)
        diffusion = mx.array(out_buf)

        # MLX: apply Gray-Scott reaction + feed/kill
        A, B   = state[0, 0], state[0, 1]
        lap_A  = diffusion[0, 0]
        lap_B  = diffusion[0, 1]
        AB2    = A * B * B
        new_A  = mx.clip(A + lap_A - AB2 + f * (1.0 - A), 0.0, 1.0)
        new_B  = mx.clip(B + lap_B + AB2 - (f + k) * B,   0.0, 1.0)
        state  = mx.stack([new_A, new_B], axis=0)[None]

        if step % save_every == 0:
            val = state[0, 0] - state[0, 1]
            mx.eval(val)
            val_np = np.asarray(val)
            val_np = (val_np - val_np.min()) / (val_np.max() - val_np.min() + 1e-8)
            r_ch   = (val_np * 255).astype(np.uint8)
            g_ch   = (val_np * 200).astype(np.uint8)
            b_ch   = ((1.0 - val_np) * 255).astype(np.uint8)
            frames.append(Image.fromarray(np.stack([r_ch, g_ch, b_ch], axis=-1), mode="RGB"))
            print(f"    frame {len(frames)}/{frames_out}  (step {step})", end="\r")

    print(f"\n[3] Saving → {output_file}")
    frames[0].save(output_file, save_all=True, append_images=frames[1:], optimize=False, duration=50, loop=0)
    print(f"Done! Saved to {output_file}")
    os.system(f"open {output_file}")


def run_life(grid_size=128, steps=200, output_file="game_of_life.gif"):
    """
    Conway's Game of Life on ANE.
    Classic cellular automaton: cells live or die based on neighbor count.

    Work split:
      ANE → counts live neighbors via an all-ones (center=0) kernel
      MLX → applies birth/survival rules as a threshold operation

    Rules:
      Birth:    dead cell with exactly 3 neighbors → alive
      Survival: live cell with 2 or 3 neighbors   → stays alive
      Death:    everything else                    → dead
    """
    c, h, w = 1, grid_size, grid_size

    weights_np = np.array([[[[1., 1., 1.],
                              [1., 0., 1.],
                              [1., 1., 1.]]]], dtype=np.float32)

    bridge = ANEBridge()
    blob   = build_weight_blob(weights_np)
    mil    = make_nca_mil(c, h, w)

    print("[1] Compiling Game of Life kernel on ANE...")
    in_bytes = out_bytes = c * h * w * 4
    kernel_ptr = bridge.compile_model(mil, blob, in_bytes, out_bytes)
    print("    Compilation done.")

    # ─── EXPERIMENT KNOB: Initial condition ───────────────────────────────────
    # Try density: change 0.15 to 0.4 for denser (quicker stabilizing) soup
    mx.random.seed(0)
    state = (mx.random.uniform(shape=(h, w)) < 0.15).astype(mx.float32)[None, None]

    out_buf = np.zeros((1, c, h, w), dtype=np.float32)
    frames  = []

    print(f"[2] Running {steps} generations...")
    for step in range(steps):
        mx.eval(state)
        bridge.evaluate(kernel_ptr,
                        np.asarray(state).ctypes.data,
                        out_buf.ctypes.data,
                        in_bytes, out_bytes)
        n     = mx.array(out_buf[0, 0])
        alive = state[0, 0] > 0.5

        # Birth: exactly 3 neighbors; Survival: alive with 2 or 3
        new_state = mx.where((n > 2.5) & (n < 3.5) | (alive & (n > 1.5) & (n < 3.5)),
                             1.0, 0.0)
        state = new_state[None, None]

        frames.append(_to_pil_gray(state[0, 0]).convert("RGB"))

    print(f"[3] Saving → {output_file}")
    frames[0].save(output_file, save_all=True, append_images=frames[1:], optimize=False, duration=80, loop=0)
    print(f"Done! Saved to {output_file}")
    os.system(f"open {output_file}")


def run_image(image_path=None, steps=30, output_file="image_edges.gif"):
    """
    Iterative edge detection / sharpening on a real image using ANE.
    Feed any photo as the initial state and watch the ANE extract structure.

    Work split:
      ANE → applies Laplacian edge kernel repeatedly across the whole image
      MLX → abs + per-frame normalization

    EXPERIMENT KNOBS:
      image_path — path to any image file (JPG, PNG, etc.)
                   if None, a geometric test pattern is generated
      steps      — more steps = edges become more pronounced / abstract
      kernel     — swap for sharpen, blur, or other convolution effects
    """
    c, h, w = 1, 128, 128

    # ─── EXPERIMENT KNOB 1: Kernel ────────────────────────────────────────────
    # Current: Laplacian edge detection
    # Try sharpen: [[ 0,-1, 0],[-1, 5,-1],[ 0,-1, 0]]
    weights_np = np.array([[[[ 0.0, -1.0,  0.0],
                              [-1.0,  4.0, -1.0],
                              [ 0.0, -1.0,  0.0]]]], dtype=np.float32)

    bridge = ANEBridge()
    blob   = build_weight_blob(weights_np)
    mil    = make_nca_mil(c, h, w)

    print("[1] Compiling edge detection kernel on ANE...")
    in_bytes = out_bytes = c * h * w * 4
    kernel_ptr = bridge.compile_model(mil, blob, in_bytes, out_bytes)
    print("    Compilation done.")

    # ─── EXPERIMENT KNOB 2: Input image ───────────────────────────────────────
    if image_path and os.path.exists(image_path):
        img      = Image.open(image_path).convert("L").resize((w, h))
        state_2d = mx.array(np.array(img, dtype=np.float32) / 255.0)
        print(f"    Loaded image: {image_path}")
    else:
        print("    No image path given — using geometric test pattern.")
        yy, xx   = np.mgrid[-1:1:h*1j, -1:1:w*1j]
        r_grid   = np.sqrt(xx**2 + yy**2)
        state_2d = mx.array((np.sin(r_grid * 20) * 0.5 + 0.5).astype(np.float32))

    state   = state_2d[None, None]   # [1, 1, H, W]
    out_buf = np.zeros((1, c, h, w), dtype=np.float32)
    frames  = []

    frames.append(_to_pil_gray(state[0, 0]).convert("RGB"))   # starting frame

    print(f"[2] Running {steps} edge detection passes on ANE...")
    for step in range(steps):
        mx.eval(state)
        bridge.evaluate(kernel_ptr,
                        np.asarray(state).ctypes.data,
                        out_buf.ctypes.data,
                        in_bytes, out_bytes)
        state   = mx.array(out_buf)
        state   = mx.abs(state)

        max_val = state[0, 0].max()
        mx.eval(max_val)
        if float(max_val) > 1e-6:
            state = state / float(max_val)

        frames.append(_to_pil_gray(state[0, 0]).convert("RGB"))

    print(f"[3] Saving → {output_file}")
    frames[0].save(output_file, save_all=True, append_images=frames[1:], optimize=False, duration=100, loop=0)
    print(f"Done! Saved to {output_file}")
    os.system(f"open {output_file}")


if __name__ == "__main__":
    experiment = sys.argv[1] if len(sys.argv) > 1 else "heat"

    experiments = {
        "heat":     run_simulation,
        "reaction": run_reaction_diffusion,
        "life":     run_life,
        "image":    run_image,
    }

    if experiment not in experiments:
        print(f"Unknown experiment '{experiment}'.")
        print(f"Available: {' | '.join(experiments.keys())}")
        sys.exit(1)

    if experiment == "image" and len(sys.argv) > 2:
        run_image(image_path=sys.argv[2])
    else:
        experiments[experiment]()
