# VS Code Setup Guide
## How to Run Hybrid Split-Federated Learning Project in VS Code

---

## Prerequisites

### 1. Python Installation
- **Python 3.7 or higher** (Python 3.10+ recommended)
- Check if Python is installed:
  ```bash
  python --version
  ```
  or
  ```bash
  py --version
  ```

### 2. VS Code Extensions
Install these extensions in VS Code:
- **Python** (by Microsoft) - Essential for Python development
- **Pylance** (by Microsoft) - Python language server (usually auto-installed with Python extension)

**To install extensions:**
1. Open VS Code
2. Press `Ctrl+Shift+X` (or `Cmd+Shift+X` on Mac)
3. Search for "Python" and install the official Microsoft extension

---

## Step-by-Step Setup

### Step 1: Open Project in VS Code

1. Open VS Code
2. Click **File → Open Folder**
3. Navigate to: `Capstone Project Mid Evaluation/split_federated_learning`
4. Click **Select Folder**

### Step 2: Select Python Interpreter

1. Press `Ctrl+Shift+P` (or `Cmd+Shift+P` on Mac)
2. Type: `Python: Select Interpreter`
3. Choose your Python installation (Python 3.10 or higher recommended)
4. VS Code will show the selected interpreter in the bottom-right corner

**Alternative:** Click on the Python version in the bottom-right status bar to change interpreter

### Step 3: Install Dependencies

Open the integrated terminal in VS Code:
- Press `` Ctrl+` `` (backtick) or
- Go to **Terminal → New Terminal**

Then run:

```bash
pip install -r requirements.txt
```

Or if `pip` doesn't work, try:

```bash
py -m pip install -r requirements.txt
```

**Expected output:**
```
Collecting torch...
Collecting torchvision...
Collecting numpy...
Successfully installed torch torchvision numpy ...
```

### Step 4: Verify Installation

In the VS Code terminal, test the imports:

```bash
python -c "import torch; import torchvision; import numpy; print('All packages installed successfully!')"
```

Or:

```bash
py -c "import torch; import torchvision; import numpy; print('All packages installed successfully!')"
```

---

## Running the Project

### Method 1: Run from Terminal (Recommended)

1. Open terminal in VS Code: `` Ctrl+` ``
2. Navigate to project directory (if not already there):
   ```bash
   cd split_federated_learning
   ```
3. Run the training script:
   ```bash
   python train.py
   ```
   or
   ```bash
   py train.py
   ```

### Method 2: Run from VS Code Run Button

1. Open `train.py` in VS Code
2. Click the **▶ Run** button in the top-right corner
3. Or press `F5` to start debugging

### Method 3: Run with Debugging

1. Open `train.py`
2. Set a breakpoint (click left of line number or press `F9`)
3. Press `F5` to start debugging
4. Use debugging controls to step through code

---

## Project Structure in VS Code

Your VS Code workspace should look like:

```
split_federated_learning/
├── .vscode/                    # VS Code settings (optional)
├── __init__.py
├── train.py                    # ← Main file to run
├── client_model.py
├── server_model.py
├── dataset_loader.py
├── federated_aggregation.py
├── privacy_mechanism.py
├── requirements.txt            # ← Dependencies
├── README.md
├── visualizations.html
└── data/                       # MNIST dataset (created on first run)
    └── MNIST/
```

---

## VS Code Configuration (Optional)

### Create `.vscode/settings.json` for Better Experience

Create a folder `.vscode` in your project root, then create `settings.json`:

```json
{
    "python.defaultInterpreterPath": "python",
    "python.terminal.activateEnvironment": true,
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": false,
    "python.formatting.provider": "autopep8",
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true
    }
}
```

### Create `.vscode/launch.json` for Debugging

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: Train Model",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/train.py",
            "console": "integratedTerminal",
            "justMyCode": true
        }
    ]
}
```

Now you can press `F5` to run with debugging!

---

## Expected Output

When you run `train.py`, you should see:

```
======================================================================
HYBRID SPLIT-FEDERATED LEARNING SYSTEM
======================================================================
PyTorch Version: 2.10.0
Device: CPU
======================================================================

Privacy Protection: Enabled
  - Gradient noise: True
  - Activation noise: False

Loading and partitioning MNIST dataset...
Dataset partitioned into 3 clients
Data distribution: IID
  Client 1: 20000 samples
  Client 2: 20000 samples
  Client 3: 20000 samples

Test set: 10000 samples

Initializing models...
Client models: 3 instances
Server model: 1 instance

======================================================================
STARTING TRAINING
======================================================================

Epoch 1/5
----------------------------------------------------------------------
  Client 1 - Average Loss: 2.1234 (Samples: 20000)
  Client 2 - Average Loss: 2.1456 (Samples: 20000)
  Client 3 - Average Loss: 2.1345 (Samples: 20000)
  Global Model - Test Accuracy: 45.23% | Test Loss: 1.9876

...
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

**Solution:**
1. Make sure you're in the correct directory
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Verify Python interpreter is correct (bottom-right of VS Code)

### Issue: "Python not found" or "py is not recognized"

**Solution:**
1. Install Python from [python.org](https://www.python.org/downloads/)
2. Make sure to check "Add Python to PATH" during installation
3. Restart VS Code after installation

### Issue: Wrong Python version selected

**Solution:**
1. Press `Ctrl+Shift+P`
2. Type: `Python: Select Interpreter`
3. Choose the correct Python version (3.7+)

### Issue: Terminal shows different Python

**Solution:**
1. Check which Python is being used:
   ```bash
   python --version
   ```
2. If wrong, use full path or create a virtual environment

### Issue: Slow first run

**Solution:**
- First run downloads MNIST dataset (~60MB)
- This is normal and only happens once
- Subsequent runs will be faster

---

## Using Virtual Environment (Recommended)

For better isolation, use a virtual environment:

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Select Virtual Environment in VS Code

1. Press `Ctrl+Shift+P`
2. Type: `Python: Select Interpreter`
3. Choose the interpreter from `venv` folder

---

## Quick Reference

| Action | Shortcut/Command |
|--------|----------------|
| Open Terminal | `` Ctrl+` `` |
| Run Python File | `F5` (with launch.json) or `▶ Run` button |
| Select Interpreter | `Ctrl+Shift+P` → "Python: Select Interpreter" |
| Install Packages | `pip install -r requirements.txt` |
| Run Training | `python train.py` or `py train.py` |

---

## Requirements Summary

### System Requirements
- ✅ Python 3.7+ (3.10+ recommended)
- ✅ VS Code with Python extension
- ✅ Internet connection (for first-time dataset download)
- ✅ ~500MB disk space (for dependencies and dataset)

### Python Packages (auto-installed via requirements.txt)
- ✅ torch (PyTorch)
- ✅ torchvision
- ✅ numpy

### VS Code Extensions
- ✅ Python (Microsoft)
- ✅ Pylance (usually auto-installed)

---

## Next Steps

1. ✅ Open project in VS Code
2. ✅ Install Python extension
3. ✅ Select Python interpreter
4. ✅ Install dependencies: `pip install -r requirements.txt`
5. ✅ Run training: `python train.py`
6. ✅ View visualizations: Open `visualizations.html` in browser

---

**You're all set! Happy coding! 🚀**
