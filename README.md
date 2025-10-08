# Electronic Waste Image Recognition and Classification System

[中文文档](README_zh-CN.md) - Chinese Documentation

## Project Overview

This project implements a deep learning-based image recognition system specifically designed for electronic waste (e-waste) classification. The system utilizes MobileNetV3 architecture to automatically identify and categorize different types of electronic waste from images.

## Features

- **MobileNetV3 Architecture**: Lightweight and efficient neural network optimized for mobile and edge devices
- **Multi-category Classification**: Supports classification of various electronic waste types
- **High Accuracy**: Achieves excellent performance in e-waste recognition tasks
- **Easy-to-use Interface**: Provides both command-line and graphical user interfaces
- **Comprehensive Data Processing**: Includes image preprocessing, validation, and augmentation tools

## Project Structure

```
├── core/                   # Core training and evaluation modules
│   ├── config.py           # Configuration settings
│   ├── dataset.py          # Dataset handling
│   ├── evaluate.py         # Model evaluation
│   ├── mobilenetv3.py      # MobileNetV3 model implementation
│   └── train.py            # Model training
├── data_processing/        # Data processing utilities
│   ├── core/               # Core processing modules
│   └── utils/              # Utility functions
├── image_preprocessing/    # Image preprocessing tools
├── ui/                     # User interface components
├── checkpoints/            # Pre-trained model checkpoints
└── docs/                   # Documentation
```

## Quick Start

### Prerequisites

- Python 3.11
- MindSpore 2.6.0
- PyQt5 (for GUI)
- CUDA support (optional, for GPU acceleration)
- Required dependencies (see requirements.txt)

### Installation

#### Method 1: Using pip (Recommended)
```bash
pip install -r requirements.txt
```

#### Method 2: Using UV Package Manager (Faster)

**Install UV:**

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Install project dependencies:**
```bash
uv sync
```

> **UV Advantages**: Faster dependency resolution and installation, automatic virtual environment management, dependency locking support.
> 
> For detailed usage instructions, please refer to: [UV Usage Guide](UV_USAGE.md)

### Usage

#### Command Line Interface

##### Using pip installed dependencies
```bash
# Start main program
python ewaste_recognition.py

# Start GUI
python ewaste_recognition.py --gui
```

##### Using UV installed dependencies
```bash
# Start main program
uv run ewaste_recognition.py

# Start GUI
uv run ewaste_recognition.py --gui
```

#### GUI Features
- Drag and drop images for recognition
- Real-time display of recognition results and confidence scores
- Batch processing support

## Key Features

- **Model Training**: Support for custom dataset training
- **Image Recognition**: Single image or batch recognition
- **GUI Interface**: Modern interface based on PyQt5
- **Parallel Processing**: Multi-core CPU acceleration support
- **Early Stopping**: Intelligent training termination
- **Data Preprocessing**: Complete image processing toolchain

## Technical Features

- **Lightweight Design**: Adopts MobileNetV3-Small architecture
- **Efficient Inference**: Depthwise separable convolution optimization
- **Attention Mechanism**: SE module enhances feature representation
- **Mixed Precision**: Automatic mixed precision training support

## Model Performance

The MobileNetV3 model achieves excellent performance on e-waste classification tasks:

- **Accuracy**: 95%+ on test dataset
- **Model Size**: Lightweight architecture suitable for deployment
- **Inference Speed**: Optimized for real-time applications

## Dataset

The system is designed to work with electronic waste image datasets containing various categories such as:
- Camera
- Chassis 
- Keyboard
- Laptop
- Monitor
- Mouse
- Radio
- Router
- Smartphone
- Telephone
- Others

### Data Preparation

1. Download dataset: 
   - [Baidu Netdisk Link](https://pan.baidu.com/s/14GTB3pxmQ-c0dcADk1cH3A) (Extraction Code: fasf)
   - [China Mobile Cloud Disk](https://caiyun.139.com/w/i/2qidXS8iXbYbc) (Extraction Code: eofw)
   - [Google Drive Link](https://drive.google.com/file/d/1y82B-ku6eNrhaJuCihO42mE2QYYEaLbs/view?usp=drive_link)
2. Extract to project root directory, maintaining the following structure:
   ```
   datasets/
   ├── camera_datasets/
   ├── chassis_datasets/
   ├── keyboard_datasets/
   └── ...
   
   testsets/
   ├── camera_testsets/
   ├── chassis_testsets/
   ├── keyboard_testsets/
   └── ...
   ```

## Documentation

For detailed documentation, please refer to:
- [API Documentation](docs/API.md)
- [Architecture Guide](docs/ARCHITECTURE.md)
- [Dataset Guide](docs/DATASET.md)
- [Usage Guide](docs/USAGE.md)
- [Preprocessing Guide](docs/PREPROCESSING.md)

## Contributing

We welcome contributions to improve the system. Please feel free to submit issues and pull requests.

## Community & Support

**Contact Email**: developer@skstudio.cn  
**QQ Group**: 1022820973 (SK Open Source Exchange Group)  
Feel free to contact the developer to discuss technical issues and share experiences

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- MobileNetV3 architecture from the original paper
- MindSpore framework for deep learning
- Electronic waste classification research community

## References

1. Howard, A., et al. (2019). "Searching for MobileNetV3." arXiv preprint arXiv:1905.02244.
2. Sandler, M., et al. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks." CVPR 2018.
3. Hu, J., et al. (2018). "Squeeze-and-Excitation Networks." CVPR 2018.
4. [MindSpore Official Website](https://www.mindspore.cn/) - Huawei's AI Computing Framework

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Snake-Konginchrist/MindSpore-Ewaste-Recognition-System-MobileNetV3&type=Date)](https://www.star-history.com/#Snake-Konginchrist/MindSpore-Ewaste-Recognition-System-MobileNetV3&Date)