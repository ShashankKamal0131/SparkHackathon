#!/bin/bash
###############################################################################
# Test deployment script - runs critical parts without interactive prompt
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
VENV_PATH="$PROJECT_ROOT/venv"

print_step() {
    echo -e "${GREEN}► $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Activate virtual environment
source "$VENV_PATH/bin/activate"

# Set CUDA environment variables
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/targets/sbsa-linux/lib:$LD_LIBRARY_PATH

# Test 1: Check PyTorch CUDA
print_step "Testing PyTorch CUDA availability..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
else:
    raise RuntimeError('CUDA not available')
" || {
    print_error "PyTorch CUDA test FAILED"
    exit 1
}
print_success "PyTorch CUDA test passed"

# Test 2: Test marshmallow compatibility
print_step "Testing marshmallow compatibility..."
python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
from src.core import marshmallow_compat
import marshmallow as ma
print(f'Marshmallow version: {ma.__version__}')
print(f'Version info available: {hasattr(ma, \"__version_info__\")}')
if hasattr(ma, '__version_info__'):
    print(f'Version info: {ma.__version_info__}')
" || {
    print_error "Marshmallow compatibility test FAILED"
    exit 1
}
print_success "Marshmallow compatibility test passed"

# Test 3: Test pymilvus import
print_step "Testing pymilvus import..."
python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
from src.core import marshmallow_compat
import pymilvus
print('pymilvus imported successfully')
" || {
    print_error "pymilvus import test FAILED"
    exit 1
}
print_success "pymilvus import test passed"

# Test 4: Test critical imports
print_step "Testing critical imports..."
python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
from src.core import marshmallow_compat
import torch
import pymilvus
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
print('All critical imports successful')
" || {
    print_error "Critical imports test FAILED"
    exit 1
}
print_success "Critical imports test passed"

# Test 5: Test GPU availability
print_step "Testing GPU availability..."
python -c "
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA not available - GPU is REQUIRED')
print(f'GPU Count: {torch.cuda.device_count()}')
print(f'GPU Name: {torch.cuda.get_device_name(0)}')
print('GPU test passed - CUDA is available')
" || {
    print_error "GPU test FAILED"
    exit 1
}
print_success "GPU test passed"

# Test 6: Test memory and GPU monitors
print_step "Testing memory and GPU monitors..."
python -c "
import sys
import os
sys.path.insert(0, os.path.abspath('.'))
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
" || {
    print_error "Monitor test FAILED"
    exit 1
}
print_success "Monitor test passed"

echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║                 All Tests Passed! 🎉                                 ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════════════════╝${NC}"
