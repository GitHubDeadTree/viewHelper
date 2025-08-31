# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

1. 如果需要写.md文档，若用户没有提供文档的保存地址，则需要询问用户。
2. 你的代码禁止包含任何中文（包括注释）。注释只能用英文。
3. 你的代码禁止包含任何unicode字符（包括注释，例如表情符号），你可以用【】括住文字来代替unicode符号，例如【ERROR】，【OK】。
4. 写完代码就写文档，不需要编译运行。每完成一个任务，需要写一个新的.md文档，说明当前任务的实现情况。包括但不限于：实现了哪些功能？遇到了哪些错误？如何修复所有这些错误的。用中文写。
5. 测试用代码应该保存到/test文件夹中
6. plan模式结束后，需要将写好的plan保存为.md文档
7. 每当完成一个里程碑，提醒用户保存git
8. 每次修复报错，修改完成后，说明你修改的地方，引用相关代码块，保存在.md文档。包括但不限于：实现了哪些功能？遇到了哪些错误？如何修复所有这些错误的。用中文回答。
9. 如果正在开发的功能发生报错，或不符合预期，应该定位问题代码，并说明如何修改。禁止直接禁用这个功能或回退到某个版本
10. 对于错误处理策略，谨慎使用fallback，宁缺毋滥，很多时候使用fallback会导致错误的结果，且难以发现。因此，什么时候应该报错而不是fallback，由你自己思考。

## Commands

### Python Scripts

- `python cir_calculator_los.py` - Main CIR calculator with Line-of-Sight formula integration
- `python demo_los_calculator.py` - Demo script to test basic functionality
- `python cir_calculator.py` - Original CIR calculator (legacy)

### Common Development Tasks

- No specific linting or testing commands are configured
- Results are automatically saved in `CIRResult/` directory structure
- Configuration files are managed automatically (JSON format)

## Code Architecture

### Core Components

**CIRCalculatorWithLoS** (cir_calculator_los.py:454)

- Main calculator class extending the original CIRCalculator
- Implements mixed-mode calculation: LoS via theoretical formulas, NLoS via path tracing
- Handles automatic path separation based on ReflectionCount field

**Configuration Managers**

- `LightSourceManager` (cir_calculator_los.py:265): Manages LED light source parameters
- `PDManager` (cir_calculator_los.py:41): Manages photodetector configurations

### Key Calculation Methods

**Path Separation** (cir_calculator_los.py:521)

- Automatically separates LoS (ReflectionCount=0) and NLoS (ReflectionCount>0) paths
- Enables mixed-mode processing for computational efficiency

**LoS Formula Calculation** (cir_calculator_los.py:590)

- Uses theoretical VLC channel formulas for direct line-of-sight paths
- Calculates emission angles, reception angles, and geometric distances
- Applies Lambertian radiation pattern and photodetector field-of-view constraints

**Mixed-Mode Processing** (cir_calculator_los.py:748)

- Combines LoS theoretical calculations with NLoS path tracing results
- Maintains energy conservation through power normalization

### Data Structures

**Configuration Files**

- `light_source_config.json`: LED positions, powers, beam angles, normal vectors
- `pd_config.json`: Photodetector area, field-of-view, position, normal vectors

**Input Data Format**

- CSV files with path tracing data including: PathLength_m, EmissionAngle_rad, ReceptionAngle_rad, ReflectionCount, BasePosition coordinates, Vertex coordinates

**Output Structure**

```
CIRResult/
├── results_[filename]/
│   ├── [filename]_CIR_Analysis.png        # Main analysis plots
│   ├── [filename]_CIR_Results.csv         # Discrete CIR data
│   ├── [filename]_Evaluation_Results.json # Comprehensive metrics
│   └── [filename]_Evaluation_Plots.png    # Enhanced evaluation dashboard
```

### Power Units and Energy Conservation

**Critical Power Unit Handling**

- All internal calculations use WATTS (W) as base unit
- User input supports both W and mW (automatically converted)
- Energy conservation enforced through power normalization (cir_calculator_los.py:781)
- LoS power is calculated using theoretical channel gain formulas

### Visualization System

**Multi-layered Analysis**

- CIR impulse response (linear and log scale) with LoS components highlighted
- Path length distribution comparison (LoS euclidean vs NLoS traced distances)
- Angle analysis with LoS theoretical data overlaid on NLoS traced data
- Reflection count analysis separating LoS and NLoS contributions

## Important Implementation Details

### LoS Distance Calculation

- Uses euclidean distance between LED and PD positions (cir_calculator_los.py:959)
- Separate from NLoS path tracing distances for accuracy
- Essential for theoretical formula validation

### PD Parameter Extraction

- Calculates representative PD parameters from first LoS path (cir_calculator_los.py:546)
- Uses configuration file values when available
- Falls back to path tracing data extraction if needed

### Debug and Logging

- LoS calculation includes optional debug logging to timestamped files
- Comprehensive error handling with graceful degradation
- Validation statistics computed for data quality assessment

## Configuration Requirements

- Light source configuration must include: position, normal_vector, power_W, half_power_angle_deg
- PD configuration must include: position, normal_vector, area_m2, fov_deg
- Both configuration files use JSON format with automatic creation if missing
- System parameters include refractive_index and environment_factor for both light sources and PDs

## Special Considerations

### Mixed-Mode Benefits

- Computational efficiency: theoretical calculation for dominant LoS paths
- Physical accuracy: full path tracing for complex multipath NLoS
- Complete channel modeling: combines both approaches seamlessly

### Power Normalization

- Essential for energy conservation across mixed calculation modes
- Applied after combining LoS and NLoS power calculations
- Maintains physical consistency in total received power

This codebase implements a sophisticated VLC (Visible Light Communication) channel impulse response calculator that combines theoretical calculations with ray-tracing simulation for comprehensive and efficient channel modeling.
