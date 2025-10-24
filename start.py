"""
Quick Start Script for Heart Disease Predictor
Installs dependencies and starts the application
"""
import subprocess
import sys
import os

def run_command(cmd, description):
    """Run a command and print status"""
    print(f"\n{'='*60}")
    print(f"📦 {description}")
    print(f"{'='*60}")
    try:
        subprocess.run(cmd, check=True, shell=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        return False

def main():
    print("🩺 Heart Disease Predictor - Quick Start")
    print("="*60)
    
    # Step 1: Install production dependencies
    if not run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing production dependencies"
    ):
        print("\n⚠️ Warning: Some dependencies may not have installed")
    
    # Step 2: Install additional dependencies
    print("\n📦 Installing additional dependencies...")
    packages = ["slowapi", "filelock", "python-jose[cryptography]"]
    for package in packages:
        run_command(
            f"{sys.executable} -m pip install {package}",
            f"Installing {package}"
        )
    
    # Step 3: Check if model exists
    model_path = "app/model.pkl"
    if not os.path.exists(model_path):
        print(f"\n⚠️ Model file not found at {model_path}")
        print("🔨 Training initial model...")
        if not run_command(f"{sys.executable} train_model.py", "Training model"):
            print("❌ Failed to train model. Please run train_model.py manually.")
            return
    else:
        print(f"\n✅ Model file found at {model_path}")
    
    # Step 4: Start the application
    print("\n" + "="*60)
    print("🚀 Starting Heart Disease Predictor Application")
    print("="*60)
    print("\n📍 Application will be available at:")
    print("   - Web UI:  http://localhost:8000")
    print("   - API Docs: http://localhost:8000/api/docs")
    print("\n⏸️  Press Ctrl+C to stop the server\n")
    
    try:
        # Use uvicorn directly
        import uvicorn
        uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\n\n👋 Application stopped. Thank you!")
    except ImportError:
        # Fallback to subprocess if uvicorn import fails
        subprocess.run(
            f"{sys.executable} -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload",
            shell=True
        )

if __name__ == "__main__":
    main()
