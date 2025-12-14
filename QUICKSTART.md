# Quick Start Guide

**Get CivicNeural Austin running in 5 minutes!** ⚡

---

## Prerequisites Check

Before starting, verify you have:

```bash
# Check Python version (need 3.10+)
python3 --version

# Check NVIDIA GPU
nvidia-smi

# Check CUDA (optional but recommended)
nvcc --version

# Check Node.js (for frontend)
node --version
```

---

## Quick Deployment

### Step 1: Deploy System (2 minutes)

```bash
# Navigate to project directory
cd civicneural

# Make deployment script executable
chmod +x deploy.sh

# Run deployment
./deploy.sh
```

**What it does:**
- ✅ Verifies GPU and CUDA
- ✅ Creates virtual environment
- ✅ Installs all dependencies
- ✅ Initializes databases
- ✅ Downloads models
- ✅ Runs tests
- ✅ Configures development environment

### Step 2: Start the System

**Option A: Start Everything Together (Recommended)**
```bash
./start_all.sh
```

**Option B: Start Services Separately**

Terminal 1 - Backend:
```bash
source venv/bin/activate
./launch.sh
```

Terminal 2 - Frontend:
```bash
cd frontend
npm install  # First time only
npm run dev
```

### Step 3: Access the Interface

- **Frontend UI**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

---

## First Steps

### 1. Verify System Health

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "timestamp": "...",
  "system_stats": {...}
}
```

### 2. Ingest Sample Data

**Via Frontend UI:**
1. Go to http://localhost:3000
2. Click "Ingest Data" tab
3. Upload a JSON file with permit data

**Via API:**
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "id": "permit_001",
        "text": "Commercial building permit for 123 Main St...",
        "metadata": {
          "zone": "CBD",
          "contractor": "ABC Construction",
          "project_value": 500000
        }
      }
    ]
  }'
```

### 3. Run a Query

**Via Frontend UI:**
1. Go to "Query" tab
2. Enter: "Find commercial building permits"
3. Click "Search"

**Via API:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Find commercial building permits",
    "top_k": 10,
    "use_graph": true
  }'
```

### 4. Get VC Recommendations

**Via Frontend UI:**
1. Go to "VC Recommendations" tab
2. Customize investment criteria (optional)
3. Click "Analyze Opportunities"

**Via API:**
```bash
curl -X POST http://localhost:8000/vc-recommendations \
  -H "Content-Type: application/json" \
  -d '{
    "investment_criteria": {
      "sector": "commercial",
      "min_score": 0.6
    },
    "top_k": 20
  }'
```

---

## Verification Checklist

After deployment, verify:

- [ ] API running: `curl http://localhost:8000/health`
- [ ] Frontend accessible: Open http://localhost:3000
- [ ] GPU detected: Check logs for "GPU detected" or "CUDA available"
- [ ] Databases initialized: Check `data/` directory
- [ ] Models downloaded: Check `models/` directory

---

## Common Issues

### CUDA Not Available

**Solution:**
```bash
# The system automatically falls back to CPU
# Check if fallback is working:
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### Port Already in Use

**Solution:**
```bash
# Find process using port
lsof -i :8000  # Backend
lsof -i :3000  # Frontend

# Kill process
kill -9 <PID>

# Or use different ports
uvicorn src.api.server:app --port 8001
```

### Out of Memory

**Solution:**
```bash
# Reduce batch size in configs/config.yaml
embeddings:
  batch_size: 16  # Reduce from 32

# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache()"
```

---

## Next Steps

1. **Explore the UI**: Navigate through all tabs
2. **Ingest Real Data**: Replace sample data with actual permits
3. **Run Analysis**: Try different analysis types
4. **Train Models**: Fine-tune for your data
5. **Deploy to Production**: Configure for your infrastructure

---

## Production Build

For production/demo presentation:

### Build Frontend:
```bash
cd frontend
npm run build
```

### Serve Production Frontend:
```bash
# Option 1: Use serve
npx serve -s dist -l 3000

# Option 2: Use Python
cd dist
python -m http.server 3000
```

### Run Production Backend:
```bash
source venv/bin/activate
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## Monitoring

### Real-time Monitoring

```bash
# Terminal 1: API logs
tail -f logs/civicneural.log

# Terminal 2: GPU usage
watch -n 1 nvidia-smi

# Terminal 3: System stats
while true; do curl -s http://localhost:8000/stats | jq; sleep 5; done
```

---

## Support

If you encounter issues:

1. **Check logs**: `tail -f logs/civicneural.log`
2. **Check API docs**: http://localhost:8000/docs
3. **Check system stats**: `curl http://localhost:8000/stats | jq`
4. **Review documentation**: See `README.md` and `ARCHITECTURE.md`

---

**You're ready to go!** 🎉

The system is designed for flawless execution with:
- One-click deployment
- Automatic GPU optimization
- Strict memory safety
- Top-tier interface
- Comprehensive error handling

Perfect for your live demo on DGX Spark!
