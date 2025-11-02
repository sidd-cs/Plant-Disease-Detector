# Plant 🌱 Disease 🐛 Detection 🔎

Plant Disease Detection is an innovative machine learning project that harnesses the power of Convolutional Neural Networks (CNN) and deep learning techniques to identify and classify diseases in plants. The primary objective is to offer farmers and agricultural experts a valuable tool for swift plant health diagnosis, facilitating timely intervention and minimizing the risk of crop loss.

## ✨ Features

- 🌐 **Modern Web Interface**: Clean, responsive HTML/CSS/JavaScript frontend with dark mode support
- 🤖 **AI-Powered Detection**: Deep learning CNN model for accurate disease classification
- 📱 **Responsive Design**: Works seamlessly on desktop, tablet, and mobile devices
- 🎨 **Dark Mode**: Toggle between light and dark themes for comfortable viewing
- 📚 **Documentation Page**: Comprehensive project documentation and team information
- ⚡ **Real-time Predictions**: Fast and accurate disease detection with confidence scores

## 🎯 Current Capabilities

The model can identify **3 disease categories**:
1. **Tomato - Bacterial Spot**
2. **Potato - Early Blight**
3. **Corn - Common Rust**

## 📂 Project Structure

```
Plant-Disease-Detection/
│
├── app.py                          # Flask backend server (main application)
├── main_app.py                     # Original Streamlit app (legacy)
├── plant_disease_model.h5          # Pre-trained CNN model weights
├── Plant_Disease_Detection.ipynb   # Jupyter notebook for model training
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── PROJECT_DOCUMENTATION.md        # Complete project documentation
│
├── templates/                      # HTML templates
│   ├── index.html                  # Main web interface
│   └── docs.html                   # Documentation page
│
└── static/                         # Static assets
    ├── style.css                   # Styling (light/dark themes)
    └── script.js                   # JavaScript functionality
```

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.8 or higher** (Python 3.9-3.12 recommended)
- **pip** (Python package manager)
- **Git** (optional, for cloning the repository)

### Step 1: Clone the Repository

```bash
git clone https://github.com/SAURABHSINGHDHAMI/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

Or download and extract the ZIP file if you don't have Git installed.

### Step 2: Create a Virtual Environment (Recommended)

Creating a virtual environment is **highly recommended** to avoid conflicts with other Python projects.

#### For Windows:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate
```

#### For macOS/Linux:

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

**Note**: Once activated, you should see `(venv)` at the beginning of your command prompt, indicating the virtual environment is active.

### Step 3: Install Dependencies

With the virtual environment activated, install the required packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Important Notes:**
- The installation may take 5-10 minutes, especially for TensorFlow
- Ensure you have a stable internet connection
- If you encounter NumPy compatibility issues, the requirements.txt file already specifies `numpy<2` to avoid conflicts

### Step 4: Verify Installation

Verify that all packages are installed correctly:

```bash
python -c "import flask, tensorflow, keras, cv2; print('All packages installed successfully!')"
```

## 🏃 Running the Application

### Method 1: Using Flask (Recommended - Current Implementation)

With the virtual environment activated, run:

```bash
python app.py
```

You should see output similar to:
```
 * Running on http://0.0.0.0:8000
 * Debug mode: on
```

Then open your web browser and navigate to:
- **Local**: http://localhost:8000
- **Network**: http://127.0.0.1:8000

### Method 2: Using Streamlit (Legacy)

If you prefer the original Streamlit interface:

```bash
streamlit run main_app.py
```

The app will open at http://localhost:8501

### Troubleshooting

**Issue: Port already in use**
```bash
# Kill the process using port 8000 (Windows)
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Or change the port in app.py:
app.run(debug=True, host='0.0.0.0', port=8080)
```

**Issue: Module not found errors**
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

**Issue: NumPy/TensorFlow compatibility errors**
- The requirements.txt already includes version constraints
- Try: `pip install --upgrade --force-reinstall -r requirements.txt`

## 💻 Usage

1. **Start the application** using the instructions above
2. **Open your browser** and go to http://localhost:8000
3. **Upload an image** of a plant leaf:
   - Click the upload area or drag and drop an image
   - Supported formats: JPG, JPEG
   - Image will be automatically resized to 256×256 pixels
4. **Click "Predict Disease"** button
5. **View results**:
   - Plant type and disease name
   - Confidence score (percentage)
   - Visual confidence bar

### Navigation

- **Home**: Main prediction interface
- **Docs**: Project documentation, how it works, and team information
- **Dark Mode Toggle**: Switch between light and dark themes (top right)

## 🧠 Model Training

The model was trained using the `Plant_Disease_Detection.ipynb` notebook. It employs a Convolutional Neural Network (CNN) architecture with:

- **Input Size**: 256×256 pixels
- **Architecture**: 2 Convolutional layers + 2 Dense layers
- **Accuracy**: ~99% on test dataset
- **Classes**: 3 disease categories

To retrain or modify the model:
1. Open `Plant_Disease_Detection.ipynb` in Jupyter Notebook
2. Update the dataset path and class labels
3. Run all cells to train the model
4. Save the new model as `plant_disease_model.h5`

For detailed information on dataset creation, model architecture, and training process, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).

## 🔧 Requirements

The project uses the following Python packages (automatically installed via `requirements.txt`):

- **keras**: Deep learning framework
- **numpy<2**: Numerical computing (version constraint for compatibility)
- **flask**: Web framework for the backend
- **opencv-python-headless<4.9.0**: Image processing (headless version, compatible with NumPy 1.x)
- **tensorflow**: Deep learning library

**Note**: Version constraints are set to ensure compatibility between TensorFlow, NumPy, and other dependencies.

## 📚 Documentation

For comprehensive project documentation, including:
- Complete model architecture explanation
- Dataset creation and preprocessing guide
- Step-by-step training process
- How to extend for more diseases
- Future improvements

See **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**

## 🌟 Extending the Project

To add more disease categories:

1. **Collect dataset** for new diseases
2. **Update class labels** in the training notebook
3. **Retrain the model** with new classes
4. **Update `CLASS_NAMES`** in `app.py`
5. **Replace the model file** `plant_disease_model.h5`

Detailed instructions are available in [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md#how-to-extend-for-more-diseases).

## 🤝 Contributing

Contributions are welcome! If you'd like to contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👥 Authors

**Developed by Shwetly & Team**

## 🙏 Acknowledgments

- PlantVillage Dataset for providing plant disease images
- TensorFlow and Keras communities for excellent documentation
- All contributors and supporters of this project

## 📧 Contact

For questions, suggestions, or support, please open an issue on the GitHub repository.

---

**Made with ❤️ for farmers and agricultural experts worldwide**
