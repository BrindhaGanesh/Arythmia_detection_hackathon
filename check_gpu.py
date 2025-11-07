"""
Quick GPU/CUDA availability check
"""

import torch
import sys

print("=" * 80)
print("🔍 GPU/CUDA AVAILABILITY CHECK")
print("=" * 80)

print(f"\nPyTorch Version: {torch.__version__}")
print(f"Python Version: {sys.version}")

print("\n" + "-" * 80)
print("CUDA Status:")
print("-" * 80)

cuda_available = torch.cuda.is_available()
print(f"✅ CUDA Available: {cuda_available}")

if cuda_available:
    print(f"✅ CUDA Version: {torch.version.cuda}")
    print(f"✅ cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"✅ Number of GPUs: {torch.cuda.device_count()}")

    for i in range(torch.cuda.device_count()):
        print(f"\n📊 GPU {i}:")
        print(f"   Name: {torch.cuda.get_device_name(i)}")
        print(f"   Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        print(f"   Compute Capability: {torch.cuda.get_device_capability(i)}")

    # Test tensor operations
    print("\n🧪 Testing GPU tensor operations...")
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print("✅ GPU tensor operations work!")
        print(f"   Device: {z.device}")
    except Exception as e:
        print(f"❌ GPU test failed: {e}")
else:
    print("❌ CUDA not available!")
    print("\n🔧 To fix this:")
    print("   1. Check if you have an NVIDIA GPU:")
    print("      - Open Device Manager → Display adapters")
    print("   2. Install CUDA Toolkit:")
    print("      - Download from: https://developer.nvidia.com/cuda-downloads")
    print("   3. Install PyTorch with CUDA:")
    print("      - Visit: https://pytorch.org/get-started/locally/")
    print("      - For CUDA 11.8: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("      - For CUDA 12.1: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("\n   Current PyTorch is CPU-only version!")

print("\n" + "=" * 80)

# Check if you have NVIDIA GPU
print("\n💡 Quick Hardware Check:")
try:
    import subprocess
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        print("✅ nvidia-smi output:")
        print(result.stdout)
    else:
        print("❌ nvidia-smi not found or failed")
        print("   This means either:")
        print("   - No NVIDIA GPU")
        print("   - NVIDIA drivers not installed")
except FileNotFoundError:
    print("❌ nvidia-smi not found")
    print("   → No NVIDIA GPU detected OR drivers not installed")
except Exception as e:
    print(f"❌ Error checking GPU: {e}")

print("=" * 80)
