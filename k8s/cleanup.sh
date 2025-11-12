#!/bin/bash

set -e

echo "=== Cleaning up K8s resources ==="
echo ""

echo "Deleting training jobs..."
kubectl delete job ecg-train-fold0 --ignore-not-found
kubectl delete job ecg-train-fold1 --ignore-not-found
kubectl delete job ecg-train-fold2 --ignore-not-found
kubectl delete job ecg-train-fold3 --ignore-not-found
kubectl delete job ecg-train-fold4 --ignore-not-found
echo "Training jobs deleted"
echo ""

echo "Deleting dataset download job..."
kubectl delete job download-ptbxl-dataset --ignore-not-found
echo "Download job deleted"
echo ""

echo "Deleting PersistentVolumeClaims..."
kubectl delete pvc ptbxl-dataset-pvc --ignore-not-found
kubectl delete pvc model-checkpoints-pvc --ignore-not-found
echo "PVCs deleted"
echo ""

echo "Deleting PersistentVolumes..."
kubectl delete pv ptbxl-dataset-pv --ignore-not-found
kubectl delete pv model-checkpoints-pv --ignore-not-found
echo "PVs deleted"
echo ""

echo "=== Cleanup Complete ==="
echo ""
echo "Note: Data in hostPath directories (/data/ptbxl and /data/checkpoints) is preserved."
echo "To fully clean up, you may need to manually remove these directories from Minikube:"
echo "  minikube ssh"
echo "  sudo rm -rf /data/ptbxl /data/checkpoints"

