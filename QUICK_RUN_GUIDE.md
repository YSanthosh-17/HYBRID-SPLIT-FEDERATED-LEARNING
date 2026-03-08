# Quick Run Guide - VS Code
## Fast Setup in 5 Steps

---

## ⚡ Quick Start

### Step 1: Open in VS Code
```
File → Open Folder → Select "split_federated_learning"
```

### Step 2: Install Python Extension
- Press `Ctrl+Shift+X`
- Search "Python" → Install Microsoft's Python extension

### Step 3: Select Python Interpreter
- Press `Ctrl+Shift+P`
- Type: `Python: Select Interpreter`
- Choose Python 3.7+ (3.10+ recommended)

### Step 4: Install Dependencies
Open terminal: `` Ctrl+` `` then run:
```bash
pip install -r requirements.txt
```

### Step 5: Run the Project
```bash
python train.py
```

**That's it!** 🎉

---

## 📋 Requirements Checklist

- [ ] Python 3.7+ installed
- [ ] VS Code installed
- [ ] Python extension installed in VS Code
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Python interpreter selected in VS Code

---

## 🚀 Running Options

### Option 1: Terminal (Easiest)
1. Open terminal: `` Ctrl+` ``
2. Run: `python train.py`

### Option 2: Run Button
1. Open `train.py`
2. Click **▶ Run** button (top-right)

### Option 3: Debug Mode
1. Open `train.py`
2. Press `F5`

---

## 📦 What Gets Installed

When you run `pip install -r requirements.txt`, it installs:

- **torch** - PyTorch deep learning framework
- **torchvision** - Computer vision utilities (for MNIST)
- **numpy** - Numerical computing

**Total size:** ~500MB (first time only)

---

## ⚠️ Common Issues

| Problem | Solution |
|---------|----------|
| "ModuleNotFoundError" | Run `pip install -r requirements.txt` |
| "Python not found" | Install Python and add to PATH |
| Wrong Python version | `Ctrl+Shift+P` → "Python: Select Interpreter" |
| Slow first run | Normal! Downloads MNIST dataset (~60MB) |

---

## 📁 Project Files

**Main file to run:**
- `train.py` ← **Start here!**

**Other important files:**
- `requirements.txt` - Dependencies list
- `README.md` - Full documentation
- `VS_CODE_SETUP.md` - Detailed VS Code setup guide
- `visualizations.html` - View visualizations in browser

---

## 🎯 Expected Output

```
======================================================================
HYBRID SPLIT-FEDERATED LEARNING SYSTEM
======================================================================

Privacy Protection: Enabled
Loading and partitioning MNIST dataset...
Dataset partitioned into 3 clients

======================================================================
STARTING TRAINING
======================================================================

Epoch 1/5
  Client 1 - Average Loss: 2.1234
  Global Model - Test Accuracy: 45.23%

Epoch 2/5
  Global Model - Test Accuracy: 62.45%

...
```

---

## 💡 Pro Tips

1. **Use Virtual Environment** (optional but recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

2. **View Visualizations:**
   - Open `visualizations.html` in your browser
   - Shows architecture, workflow, and comparisons

3. **Debug Mode:**
   - Set breakpoints by clicking left of line numbers
   - Press `F5` to debug step-by-step

---

## 📞 Need More Help?

- See `VS_CODE_SETUP.md` for detailed instructions
- See `README.md` for full project documentation
- See `QUICKSTART.md` for general quick start guide

---

**Ready to run!** Open `train.py` and press `F5` or run `python train.py` in terminal! 🚀
