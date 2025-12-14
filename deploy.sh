#!/bin/bash
###############################################################################
# CivicNeural Austin - One-Click Deployment Script
# Optimized for NVIDIA DGX Spark
#
# This script handles complete system setup including:
# - Environment verification
# - Dependency installation
# - CUDA configuration
# - Database initialization
# - Model download
# - Service startup
###############################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_VERSION="3.10"
VENV_PATH="$PROJECT_ROOT/venv"
DATA_DIR="$PROJECT_ROOT/data"
MODELS_DIR="$PROJECT_ROOT/models"

# Functions
print_header() {
    echo -e "${BLUE}"
    echo "╔════════════════════════════════════════════════════════════════════╗"
    echo "║                   CivicNeural Austin Deployment                    ║"
    echo "║              Urban Growth & Infrastructure Intelligence             ║"
    echo "╚════════════════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

print_step() {
    echo -e "${GREEN}► $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

check_gpu() {
    print_step "Checking GPU availability..."
    
    if ! command -v nvidia-smi &> /dev/null; then
        print_error "nvidia-smi not found! NVIDIA drivers may not be installed."
        exit 1
    fi
    
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    
    if ! nvidia-smi | grep -q "GB10"; then
        print_warning "Expected GB10 GPU not found. System may not perform optimally."
    else
        print_success "GB10 GPU detected"
    fi
    
    # Check CUDA
    if ! command -v nvcc &> /dev/null; then
        print_error "CUDA compiler (nvcc) not found!"
        print_warning "Please install CUDA toolkit or load CUDA module"
        exit 1
    fi
    
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
    print_success "CUDA version: $CUDA_VERSION"
}

create_directories() {
    print_step "Creating directory structure..."
    
    mkdir -p "$DATA_DIR"/{raw,processed,checkpoints}
    mkdir -p "$MODELS_DIR"/{embeddings,checkpoints}
    mkdir -p "$PROJECT_ROOT"/logs
    mkdir -p "$PROJECT_ROOT"/configs
    mkdir -p "$PROJECT_ROOT"/frontend
    
    print_success "Directories created"
}

setup_python_environment() {
    print_step "Setting up Python environment..."
    
    # Check Python version
    if ! command -v python$PYTHON_VERSION &> /dev/null; then
        print_error "Python $PYTHON_VERSION not found!"
        print_warning "Please install Python $PYTHON_VERSION or update PYTHON_VERSION in script"
        exit 1
    fi
    
    # Create virtual environment
    if [ ! -d "$VENV_PATH" ]; then
        print_step "Creating virtual environment..."
        python$PYTHON_VERSION -m venv "$VENV_PATH"
        print_success "Virtual environment created"
    else
        print_success "Virtual environment already exists"
    fi
    
    # Activate virtual environment
    source "$VENV_PATH/bin/activate"
    
    # Set CUDA environment variables
    export CUDA_HOME=/usr/local/cuda-13.0
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/targets/sbsa-linux/lib:$LD_LIBRARY_PATH
    
    # Upgrade pip
    print_step "Upgrading pip..."
    pip install --upgrade pip setuptools wheel
    
    print_success "Python environment ready"
}

install_dependencies() {
    print_step "Installing dependencies..."
    
    # Install PyTorch with CUDA support - detect CUDA version
    print_step "Installing PyTorch with CUDA support..."
    
    # Detect CUDA version
    CUDA_MAJOR=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1 | cut -d'.' -f1)
    CUDA_MINOR=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1 | cut -d'.' -f2)
    CUDA_VERSION="${CUDA_MAJOR}.${CUDA_MINOR}"
    
    print_step "Detected CUDA version: $CUDA_VERSION"
    
    # Install PyTorch based on CUDA version
    # For CUDA 11.8, use cu118; for CUDA 12.x, use cu121; for CUDA 13.x, use cu124 (CUDA 12.4 compatible)
    # CUDA 13.0 runtime is backward compatible with CUDA 12.x compiled binaries
    if [ "$CUDA_MAJOR" -eq "11" ]; then
        CUDA_TAG="cu118"
    elif [ "$CUDA_MAJOR" -eq "12" ]; then
        CUDA_TAG="cu121"
    elif [ "$CUDA_MAJOR" -eq "13" ]; then
        # CUDA 13.0 is backward compatible with CUDA 12.4 builds
        CUDA_TAG="cu124"
    else
        CUDA_TAG="cu124"  # Default to latest CUDA 12.x build
    fi
    
    print_step "Installing PyTorch with CUDA tag: $CUDA_TAG"
    # Uninstall existing PyTorch if installed with wrong CUDA version
    pip uninstall -y torch torchvision torchaudio 2>/dev/null || true
    # Install PyTorch with correct CUDA version
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/$CUDA_TAG
    
    # Verify installation
    print_step "Verifying PyTorch CUDA installation..."
    python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA compiled version: {torch.version.cuda if hasattr(torch.version, \"cuda\") else \"N/A\"}')"
    
    # Install main dependencies
    print_step "Installing core dependencies..."
    pip install -r "$PROJECT_ROOT/requirements.txt"
    
    # Verify PyTorch CUDA - ENFORCE GPU USAGE
    print_step "Verifying PyTorch CUDA support..."
    python -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}')"
    
    if ! python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'"; then
        print_error "PyTorch CUDA not available after installation!"
        print_error "GPU is REQUIRED for this system. Installation cannot proceed."
        print_error "Please check:"
        print_error "  1. NVIDIA drivers are installed (nvidia-smi works)"
        print_error "  2. CUDA toolkit is installed (nvcc works)"
        print_error "  3. PyTorch CUDA version matches CUDA version"
        exit 1
    else
        print_success "PyTorch CUDA verified - GPU will be used"
    fi
    
    print_success "All dependencies installed"
}

initialize_databases() {
    print_step "Initializing databases..."
    
    # Create Milvus data directory
    mkdir -p "$DATA_DIR/milvus"
    mkdir -p "$DATA_DIR/graph"
    
    # Initialize vector database - ENFORCE GPU
    print_step "Initializing vector database (Milvus)..."
    python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
# Import marshmallow compatibility patch first
from src.core import marshmallow_compat
from src.core.vector_db import create_vector_db
from src.core.config import get_config
import torch

# Verify GPU before initializing
if not torch.cuda.is_available():
    raise RuntimeError('CUDA not available - GPU is REQUIRED for vector database')

config = get_config()
db = create_vector_db(config)
stats = db.get_stats()
print(f'Vector database initialized: {stats[\"num_entities\"]} entities')
" || {
    print_error "Vector database initialization FAILED"
    exit 1
}
    
    # Initialize graph database
    print_step "Initializing graph database..."
    python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
# Import marshmallow compatibility patch first
from src.core import marshmallow_compat
from src.core.graph_db import create_graph_db
from src.core.config import get_config
config = get_config()
db = create_graph_db(config)
print(f'Graph database initialized: {db.stats[\"node_count\"]} nodes, {db.stats[\"edge_count\"]} edges')
"
    
    print_success "Databases initialized"
}

download_models() {
    print_step "Downloading pre-trained models..."
    
    # Download sentence transformer model - ENFORCE GPU
    python -c "
import torch
from sentence_transformers import SentenceTransformer

# Verify GPU before downloading model
if not torch.cuda.is_available():
    raise RuntimeError('CUDA not available - GPU is REQUIRED')

# Download model with GPU support
device = 'cuda' if torch.cuda.is_available() else None
if device is None:
    raise RuntimeError('GPU device not available')

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)
print(f'Embedding model downloaded and loaded on {device}')
print('Model ready for GPU-accelerated inference')
"
    
    print_success "Models downloaded and verified for GPU usage"
}

run_system_tests() {
    print_step "Running system tests..."
    
    # Test imports
    python -c "
# Import marshmallow compatibility patch first
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
from src.core import marshmallow_compat

import torch
import pymilvus
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
print('All critical imports successful')
"
    
    # Test GPU - ENFORCE GPU USAGE
    print_step "Testing GPU availability..."
    python -c "
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA not available - GPU is REQUIRED')
print(f'GPU Count: {torch.cuda.device_count()}')
print(f'GPU Name: {torch.cuda.get_device_name(0)}')
print('GPU test passed - CUDA is available')
" || {
    print_error "GPU test FAILED - CUDA is not available"
    print_error "This system REQUIRES GPU. Cannot proceed without CUDA."
    exit 1
}
    
    # Test memory monitor and GPU
    python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
# Import marshmallow compatibility patch first
from src.core import marshmallow_compat
from src.core.utils import MemoryMonitor, GPUMonitor
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA not available - GPU is REQUIRED')
mem_monitor = MemoryMonitor(max_memory_gb=115)
gpu_monitor = GPUMonitor()
if not gpu_monitor.gpu_available:
    raise RuntimeError('GPU monitor reports GPU not available')
print('Memory monitoring: OK')
print('GPU monitoring: OK')
"
    
    print_success "System tests passed"
}

create_launch_script() {
    print_step "Creating launch script..."
    
    cat > "$PROJECT_ROOT/launch.sh" << 'EOF'
#!/bin/bash
# CivicNeural Austin - Launch Script

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PROJECT_ROOT/venv/bin/activate"

# Export CUDA paths
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Launch API server
cd "$PROJECT_ROOT"
python -m src.api.server
EOF
    
    chmod +x "$PROJECT_ROOT/launch.sh"
    
    print_success "Launch script created: $PROJECT_ROOT/launch.sh"
}

create_vscode_config() {
    print_step "Creating VSCode configuration..."
    
    mkdir -p "$PROJECT_ROOT/.vscode"
    
    # Create launch.json
    cat > "$PROJECT_ROOT/.vscode/launch.json" << EOF
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: API Server",
            "type": "python",
            "request": "launch",
            "module": "src.api.server",
            "console": "integratedTerminal",
            "env": {
                "PYTHONPATH": "\${workspaceFolder}",
                "CUDA_VISIBLE_DEVICES": "0"
            }
        },
        {
            "name": "Python: Train Model",
            "type": "python",
            "request": "launch",
            "module": "src.training.train",
            "args": [
                "--train_data", "data/processed/train.json",
                "--val_data", "data/processed/val.json"
            ],
            "console": "integratedTerminal",
            "env": {
                "PYTHONPATH": "\${workspaceFolder}",
                "CUDA_VISIBLE_DEVICES": "0"
            }
        }
    ]
}
EOF
    
    # Create settings.json
    cat > "$PROJECT_ROOT/.vscode/settings.json" << EOF
{
    "python.defaultInterpreterPath": "\${workspaceFolder}/venv/bin/python",
    "python.terminal.activateEnvironment": true,
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": false,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black",
    "editor.formatOnSave": true,
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true
    }
}
EOF
    
    print_success "VSCode configuration created"
}

print_summary() {
    echo ""
    echo -e "${GREEN}╔════════════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║                 Deployment Complete! 🎉                            ║${NC}"
    echo -e "${GREEN}╚════════════════════════════════════════════════════════════════════╝${NC}"
    echo ""
    echo -e "${BLUE}Next Steps:${NC}"
    echo ""
    echo "1. Activate the environment:"
    echo -e "   ${YELLOW}source venv/bin/activate${NC}"
    echo ""
    echo "2. Launch the API server:"
    echo -e "   ${YELLOW}./launch.sh${NC}"
    echo ""
    echo "3. Open in VSCode:"
    echo -e "   ${YELLOW}code .${NC}"
    echo ""
    echo "4. Access the API:"
    echo -e "   ${YELLOW}http://localhost:8000/docs${NC}"
    echo ""
    echo -e "${BLUE}Training:${NC}"
    echo -e "   ${YELLOW}python -m src.training.train --train_data data/train.json --val_data data/val.json${NC}"
    echo ""
    echo -e "${BLUE}Logs:${NC}"
    echo -e "   ${YELLOW}tail -f logs/civicneural.log${NC}"
    echo ""
}

###############################################################################
# Main Execution
###############################################################################

main() {
    print_header
    
    echo "This script will set up CivicNeural Austin on your DGX Spark system."
    echo "It will install all dependencies and configure the environment."
    echo ""
    read -p "Continue? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    
    echo ""
    check_gpu
    echo ""
    create_directories
    echo ""
    setup_python_environment
    echo ""
    install_dependencies
    echo ""
    initialize_databases
    echo ""
    download_models
    echo ""
    run_system_tests
    echo ""
    create_launch_script
    echo ""
    create_vscode_config
    echo ""
    print_summary
}

# Run main function
main
