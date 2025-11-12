#!/bin/bash

set -e

echo "=== ECG Classifier K8s Deployment ==="
echo ""

# Check if minikube is running
if ! minikube status > /dev/null 2>&1; then
    echo "Error: Minikube is not running. Please start it with 'minikube start'"
    exit 1
fi

echo "Step 1: Building Docker image..."
cd ..
docker build -t ecg-classifier:latest .
echo "Docker image built"
echo ""

echo "Step 2: Loading image into Minikube..."
minikube image load ecg-classifier:latest
echo "Image loaded into Minikube"
echo ""

echo "Step 3: Creating PersistentVolumes and Claims..."
cd k8s
kubectl apply -f pv-dataset.yaml
kubectl apply -f pvc-dataset.yaml
kubectl apply -f pv-checkpoints.yaml
kubectl apply -f pvc-checkpoints.yaml
echo "Storage created"
echo ""

echo "Step 4: Downloading PTB-XL dataset..."
kubectl apply -f job-download-dataset.yaml
echo "Waiting for dataset download to complete (this may take 5-10 minutes)..."
kubectl wait --for=condition=complete --timeout=600s job/download-ptbxl-dataset
echo "Dataset downloaded"
echo ""

echo "Step 5: Submitting training jobs for all 5 folds..."
kubectl apply -f job-train-fold0.yaml
kubectl apply -f job-train-fold1.yaml
kubectl apply -f job-train-fold2.yaml
kubectl apply -f job-train-fold3.yaml
kubectl apply -f job-train-fold4.yaml
echo "All training jobs submitted"
echo ""

echo "=== Deployment Complete ==="
echo ""
echo "Monitor training progress with:"
echo "  kubectl get jobs"
echo "  kubectl logs job/ecg-train-fold0"
echo ""
echo "View all pods:"
echo "  kubectl get pods"
echo ""
echo "To retrieve trained models:"
echo "  kubectl cp <pod-name>:/app/checkpoints ./checkpoints"

