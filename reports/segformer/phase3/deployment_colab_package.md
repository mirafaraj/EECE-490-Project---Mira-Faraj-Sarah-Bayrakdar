# Deployment Colab package status

The final deployment computation has been moved to `notebooks/final_deployment_colab.ipynb`. No final metrics are asserted by this packaging step.

Core variants are PyTorch FP32, ONNX FP32, and static ONNX INT8 on the same CPU provider and exact holdout. The notebook verifies the 269-pair validation manifest and the disjoint 32-image training-only calibration manifest before model work. It writes a record after every image and resumes only when dataset, artifact, prediction, and shape checks pass.

The existing FP16 artifact is preserved as supplementary inventory only. Training, Lebanon imagery work, and vehicle integration are outside this package.
