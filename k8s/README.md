# Kubernetes Deployment Guide

Deploy ECG classifier training on local Minikube with automated dataset download, storage provisioning, and parallel 5-fold cross-validation.

---

## Quick Start (Automated)

```bash
# Start Minikube
minikube start --cpus=6 --memory=6144

# Verify cluster is running
minikube status

cd k8s
./deploy.sh
```

The script automatically:
- Builds Docker image and loads into Minikube
- Creates PersistentVolumes for dataset and Model checkpoints
- Downloads PTB-XL dataset (cached for subsequent runs)
- Submits 5 parallel training jobs (one per fold)

**Monitor progress:**
```bash
kubectl get jobs -w              # Watch job status
kubectl logs job/ecg-train-fold0 # View job logs
```

**Access trained models:**
```bash
minikube ssh
ls -lh /data/checkpoints/        # See all 5 trained models
exit
```

**Cleanup:**
```bash
./cleanup.sh
```

**Stop/Start Minikube:**
```bash
minikube stop                    # Stop cluster
minikube start                   # Restart cluster later
```

---

## Manual Deployment

For step-by-step control:

### 1. Build and Load Image
```bash
docker build -t ecg-classifier:latest ..
minikube image load ecg-classifier:latest
```

### 2. Create Storage
```bash
kubectl apply -f pv-dataset.yaml
kubectl apply -f pvc-dataset.yaml
kubectl apply -f pv-checkpoints.yaml
kubectl apply -f pvc-checkpoints.yaml
```

### 3. Download Dataset
```bash
kubectl apply -f job-download-dataset.yaml
kubectl wait --for=condition=complete --timeout=3600s job/download-ptbxl-dataset
```

**Note:** Increase timeout if PhysioNet download is slow (default: 600s).

### 4. Submit Training Jobs
```bash
kubectl apply -f job-train-fold0.yaml
kubectl apply -f job-train-fold1.yaml
kubectl apply -f job-train-fold2.yaml
kubectl apply -f job-train-fold3.yaml
kubectl apply -f job-train-fold4.yaml
```

---

## Monitoring & Troubleshooting

### Check Status
```bash
kubectl get jobs                 # Job completion status
kubectl get pods                 # Pod status
kubectl get pv                   # PersistentVolume status
kubectl get pvc                  # PersistentVolumeClaim status
kubectl get all                  # Everything at once
```

### View Logs
```bash
kubectl logs job/ecg-train-fold0
```

### Debug Issues
```bash
kubectl describe job ecg-train-fold0                        # Detailed job info
kubectl get events --sort-by=.metadata.creationTimestamp    # Recent events
kubectl delete job ecg-train-fold0                          # Remove stuck job
minikube dashboard                                          # Visual UI
```

### Saving Models to Local Machine
```bash
kubectl get pods | grep ecg-train
kubectl cp <pod-name>:/app/checkpoints ./local-checkpoints
```

---

## Customization

### Change Model Type
Edit any `job-train-fold*.yaml` and modify `--model` argument:
- `cnn1d` (default)
- `cnn2d`

### Adjust Training Parameters
Modify arguments in job manifests:
```yaml
args:
  - "--epochs"
  - "20"              # Default: 10
  - "--batch_size"
  - "32"              # Default: 16
  - "--lr"
  - "0.0001"          # Default: 0.001
```

### Resource Limits
Each training job uses:
- **CPU:** 1 core (limit: 2 cores)
- **Memory:** 2Gi (limit: 4Gi)

Adjust in job manifests under `resources` section.

---

## Key Kubernetes Concepts Demonstrated

- **Jobs:** Batch workloads that run to completion
- **PersistentVolumes:** Storage that persists beyond pod lifecycle
- **PersistentVolumeClaims:** Storage requests for pods
- **hostPath volumes:** Local storage using Minikube node filesystem
- **Resource limits:** CPU and memory constraints
- **Parallel execution:** Running multiple jobs simultaneously
- **Volume mounting:** Sharing data between jobs

---

## Notes

- 5-fold cross-validation: dataset split into 5 equal parts, each fold tested once
- Validation prevents overfitting (memorization) and estimates real-world performance
- Dataset download skips if files exist (saves ~8GB and time on reruns)
- Model checkpoints saved to shared ReadWriteMany PVC
- hostPath storage suitable for local development only (not production)
