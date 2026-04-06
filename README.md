# ANE Canvas

This project transforms the Apple Neural Engine (ANE) into a **Hardware-Accelerated Physics Engine** and **Cellular Automaton Engine** running natively on your Mac.

It bypasses Apple's standard high-level frameworks (like CoreML) and uses reverse-engineered private APIs (`_ANECompiler`, `_ANEClient`) to unlock the ANE's raw computational power for unconventional, non-AI use cases. The reverse engineering work this project builds on:[maderix/ANE](https://github.com/maderix/ANE).

## Concept: Physics as Convolutions

The ANE is a piece of silicon specifically designed to perform convolutions extremely fast and with almost zero power consumption.

In physics simulations (like fluid dynamics, heat diffusion, or Cellular Automata), the state of a single point in the next frame depends entirely on the current state of that point and its immediate neighbors. This relationship perfectly matches a **3x3 Convolutional Filter**.

Instead of training an AI model, we *hardcode* physics rules directly into the neural network's weights. The ANE processes all pixels simultaneously, allowing for massive simulations while the main CPU and GPU remain practically asleep.

## Setup

1. Install dependencies:
   ```bash
   uv venv .venv
   source .venv/bin/activate
   uv sync --active
   ```

2. Build the C-Bridge:
   ```bash
   cd bridge
   make
   cd ..
   ```

3. Run an experiment:
   ```bash
   # Heat diffusion
   python simulator.py heat

   # Reaction-diffusion — Gray-Scott Turing patterns (stripes, spots, coral)
   python simulator.py reaction

   # Conways Game of Life
   python simulator.py life

   # Iterative edge detection on an image (omit path for test pattern)
   python simulator.py image path/to/photo.jpg
   ```

## How It Works

1. **Dynamic MIL Generation:** The Python script outputs Apple's Machine Learning Intermediate Language (MIL) as raw text. It defines a computational graph that casts a grid to `fp16` (the ANE's native format), applies a custom `3x3` convolution, and casts the result back to `fp32`.
2. **Weight Packing:** The ANE requires weights formatted in a specific memory layout with a proprietary 128-byte header followed by fp16-encoded weights. The `build_weight_blob` function packs our physics rules (e.g., a 3x3 heat diffusion matrix) into this format.
3. **Private Compiler:** The C-bridge calls the `_ANECompiler` to compile the custom MIL graph and rules into a hardware-specific executable kernel.
4. **Execution:** The CPU sends the grid to ANE memory via `IOSurface`. The ANE instantly processes the physics rules for the entire grid simultaneously. The result is read back and saved as a GIF frame.
