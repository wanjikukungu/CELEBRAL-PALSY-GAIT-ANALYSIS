#!/bin/bash
# Quick Start Script for Enhanced Multi-Modal CP Analysis System

echo "=============================================="
echo " Enhanced CP Analysis System - Quick Setup"
echo "=============================================="
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Step 1: Check Python
echo -e "${YELLOW}[1/6] Checking Python installation...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
    echo -e "${GREEN}✓ Python $PYTHON_VERSION found${NC}"
else
    echo -e "${RED}✗ Python 3 not found. Please install Python 3.8+${NC}"
    exit 1
fi

# Step 2: Create virtual environment
echo -e "\n${YELLOW}[2/6] Creating virtual environment...${NC}"
if [ ! -d "cp_env" ]; then
    python3 -m venv cp_env
    echo -e "${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "${YELLOW}→ Virtual environment already exists${NC}"
fi

# Step 3: Activate and install dependencies
echo -e "\n${YELLOW}[3/6] Installing dependencies...${NC}"
source cp_env/bin/activate

cat > requirements_enhanced.txt << 'EOF'
# Core ML
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0
matplotlib==3.7.0
seaborn==0.12.0
joblib==1.3.0
shap==0.42.0
openpyxl==3.1.0

# Deep Learning
tensorflow==2.13.0
keras==2.13.0
opencv-python==4.8.0
Pillow==10.0.0
albumentations==1.3.1
mediapipe==0.10.3

# Backend
Flask==2.3.0
Flask-CORS==4.0.0
Werkzeug==2.3.0

# Utilities
python-dotenv==1.0.0
EOF

pip install -r requirements_enhanced.txt --quiet
echo -e "${GREEN}✓ Dependencies installed${NC}"

# Step 4: Create directory structure
echo -e "\n${YELLOW}[4/6] Creating directory structure...${NC}"
mkdir -p uploads/{brain_scans,body_images,videos}
mkdir -p multimodal_cp_models
mkdir -p training_data/{brain_scans,body_images,videos}/{normal,mild_cp,moderate_cp,severe_cp}
mkdir -p logs
echo -e "${GREEN}✓ Directories created${NC}"

# Step 5: Download sample data (optional)
echo -e "\n${YELLOW}[5/6] Sample data setup...${NC}"
read -p "Download sample brain scan dataset? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Downloading sample data..."
    # This is a placeholder - replace with actual download URLs
    echo -e "${YELLOW}→ Please manually download datasets from sources in DATA_SOURCES_GUIDE.py${NC}"
else
    echo -e "${YELLOW}→ Skipped sample data download${NC}"
fi

# Step 6: Verify installation
echo -e "\n${YELLOW}[6/6] Verifying installation...${NC}"
python3 << 'EOF'
import sys
import tensorflow as tf
import numpy as np
import pandas as pd
import flask

print(f"✓ Python: {sys.version.split()[0]}")
print(f"✓ TensorFlow: {tf.__version__}")
print(f"✓ NumPy: {np.__version__}")
print(f"✓ Pandas: {pd.__version__}")
print(f"✓ Flask: {flask.__version__}")
print(f"✓ GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
EOF

if [ $? -eq 0 ]; then
    echo -e "\n${GREEN}✓ Installation successful!${NC}"
else
    echo -e "\n${RED}✗ Installation verification failed${NC}"
    exit 1
fi

# Create .env file
cat > .env << 'EOF'
FLASK_ENV=development
MODEL_PATH=multimodal_cp_models
UPLOAD_FOLDER=uploads
MAX_FILE_SIZE=104857600
EOF

# Final instructions
echo ""
echo "=============================================="
echo " Setup Complete! Next Steps:"
echo "=============================================="
echo ""
echo "1. Activate environment:"
echo "   source cp_env/bin/activate"
echo ""
echo "2. Train models (if you have data):"
echo "   python enhanced_multimodal_pipeline.py"
echo ""
echo "3. Start backend:"
echo "   python enhanced_multimodal_backend.py"
echo ""
echo "4. Start frontend (in another terminal):"
echo "   cd frontend"
echo "   npm install"
echo "   npm start"
echo ""
echo "5. Access system:"
echo "   Backend:  http://localhost:5000"
echo "   Frontend: http://localhost:3000"
echo ""
echo "6. For data sources, see:"
echo "   DATA_SOURCES_GUIDE.py"
echo ""
echo "=============================================="
echo -e "${GREEN}Happy Analyzing! 🎉${NC}"
echo "=============================================="
