# How to Run the Project in VS Code
## Simple Step-by-Step Instructions

---

## 🎯 Quick Answer

**To run the project:**
1. Open VS Code
2. Open the `split_federated_learning` folder
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `python train.py`

---

## 📝 Detailed Steps

### Step 1: Open Project in VS Code

```
1. Launch VS Code
2. Click "File" → "Open Folder"
3. Navigate to: Capstone Project Mid Evaluation/split_federated_learning
4. Click "Select Folder"
```

### Step 2: Install Python Extension (if not already installed)

```
1. Press Ctrl+Shift+X (opens Extensions)
2. Search for "Python"
3. Install "Python" by Microsoft
4. Wait for installation to complete
```

### Step 3: Select Python Interpreter

```
1. Press Ctrl+Shift+P (opens command palette)
2. Type: "Python: Select Interpreter"
3. Choose Python 3.7 or higher
4. Check bottom-right corner shows correct Python version
```

### Step 4: Open Terminal

```
Press Ctrl+` (backtick key, above Tab)
OR
Go to: Terminal → New Terminal
```

### Step 5: Install Dependencies

In the terminal, type:
```bash
pip install -r requirements.txt
```

**Wait for installation to complete** (may take 2-5 minutes first time)

**Expected output:**
```
Collecting torch...
Collecting torchvision...
Collecting numpy...
Successfully installed torch torchvision numpy ...
```

### Step 6: Run the Training Script

In the terminal, type:
```bash
python train.py
```

**OR** if `python` doesn't work, try:
```bash
py train.py
```

---

## ✅ Requirements Checklist

Before running, make sure you have:

- [ ] **Python 3.7+** installed
  - Check: `python --version` or `py --version`
  - Download from: https://www.python.org/downloads/

- [ ] **VS Code** installed
  - Download from: https://code.visualstudio.com/

- [ ] **Python Extension** in VS Code
  - Install from Extensions marketplace

- [ ] **Dependencies installed**
  - Run: `pip install -r requirements.txt`

---

## 🖥️ What You'll See When Running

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

Epoch 2/5
----------------------------------------------------------------------
  ...
```

---

## 🚀 Alternative: Run with VS Code Run Button

1. Open `train.py` file
2. Look for **▶ Run** button in top-right corner
3. Click it!
4. Or press `F5` to start debugging

---

## 📦 Requirements File Contents

The `requirements.txt` file contains:

```
torch>=1.8.0
torchvision>=0.9.0
numpy>=1.19.0
```

These are automatically installed when you run:
```bash
pip install -r requirements.txt
```

---

## ⚠️ Troubleshooting

### Problem: "ModuleNotFoundError: No module named 'torch'"

**Solution:**
```bash
pip install -r requirements.txt
```

### Problem: "python is not recognized"

**Solution:**
- Make sure Python is installed
- Try using `py` instead of `python`
- Or use full path to Python executable

### Problem: Wrong Python version

**Solution:**
1. Press `Ctrl+Shift+P`
2. Type: `Python: Select Interpreter`
3. Choose correct version (3.7+)

### Problem: Slow first run

**Solution:**
- This is normal! First run downloads MNIST dataset (~60MB)
- Subsequent runs will be faster

---

## 📚 More Help

- **Quick Setup:** See `QUICK_RUN_GUIDE.md`
- **Detailed VS Code Setup:** See `VS_CODE_SETUP.md`
- **Full Documentation:** See `README.md`
- **General Quick Start:** See `QUICKSTART.md`

---

## 🎓 Summary

**Minimum Requirements:**
- Python 3.7+
- VS Code with Python extension
- Dependencies: torch, torchvision, numpy

**To Run:**
```bash
pip install -r requirements.txt
python train.py
```

**That's it!** 🎉

---

**Need help?** Check the troubleshooting section or see the detailed guides!
