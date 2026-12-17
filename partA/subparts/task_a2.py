import sys
import numpy as np

sys.path.append('partA/subparts')
import task_a1

xTrain = task_a1.xTrain
xTest = task_a1.xTest
yTrain = task_a1.yTrain
yTest = task_a1.yTest

featureNames = ['intercept'] + list(task_a1.xDf.columns)

# A.2.1 Form normal equations matrices
xTx = xTrain.T @ xTrain
xTy = xTrain.T @ yTrain

# A.2.2 Solve normal equations without forming explicit matrix inverse
thetaNormal = np.linalg.solve(xTx, xTy)

# A.2.3 Condition numbers and numerical stability
sX = np.linalg.svd(xTrain, compute_uv=False)
condX = sX[0] / sX[-1]

sXtX = np.linalg.svd(xTx, compute_uv=False)
condXtX_svd = sXtX[0] / sXtX[-1]

eigVals = np.linalg.eigvalsh(xTx)
eigValsSorted = np.sort(eigVals)[::-1]
condXtX_eig = eigValsSorted[0] / eigValsSorted[-1]

squaredCondX = condX ** 2
diffSvd = abs(condXtX_svd - squaredCondX)
diffEig = abs(condXtX_eig - squaredCondX)

# A.2.4 Residual orthogonality check
yTrainPred = xTrain @ thetaNormal
trainResiduals = yTrain - yTrainPred
residualOrthogonality = xTrain.T @ trainResiduals
maxOrthogonalityViolation = np.max(np.abs(residualOrthogonality))

# A.2.5 Test set performance metrics
yTestPred = xTest @ thetaNormal
testResiduals = yTest - yTestPred

trainRmse = np.sqrt(np.mean(trainResiduals**2))
testRmse = np.sqrt(np.mean(testResiduals**2))
trainMae = np.mean(np.abs(trainResiduals))
testMae = np.mean(np.abs(testResiduals))

ssTotalTest = np.sum((yTest - np.mean(yTest))**2)
ssResidTest = np.sum(testResiduals**2)
testR2 = 1.0 - (ssResidTest / ssTotalTest)

print("Task A.2 Normal Equations Solution and Numerical Stability")
print("\n  A.2.1 Estimated Parameter Coefficients (thetaNormal):")
for name, val in zip(featureNames, thetaNormal):
    print(f"        {name:16s} : {val:10.4f}")

print("\n  A.2.2 Singular Value Analysis of Design Matrix X:")
print(f"        sigma_max(X) : {sX[0]:.6f}")
print(f"        sigma_min(X) : {sX[-1]:.6f}")
print(f"        kappa(X)     : {condX:.6f}")

print("\n  A.2.3 Condition Number Analysis of Normal Matrix X^T X:")
print(f"        kappa(X^T X) via SVD         : {condXtX_svd:.6f}")
print(f"        kappa(X^T X) via Eigenvalues : {condXtX_eig:.6f}")

print("\n  A.2.4 Numerical Verification of Condition Squaring Theorem:")
print(f"        (kappa(X))^2                 : {squaredCondX:.6f}")
print(f"        Absolute difference (SVD)    : {diffSvd:.4e}")
print(f"        Absolute difference (Eig)    : {diffEig:.4e}")
print("        Stability significance: Squaring doubles the loss of digits of accuracy, making direct inversion risky.")

print(f"\n  A.2.5 Residual Orthogonality Check max|X^T r|: {maxOrthogonalityViolation:.4e} (Orthogonal to column space)")

print("\n  A.2.6 Evaluation Performance Summary:")
print(f"        Train RMSE: {trainRmse:.4f} runs | Train MAE: {trainMae:.4f} runs | Train R^2: {1.0 - np.sum(trainResiduals**2)/np.sum((yTrain - np.mean(yTrain))**2):.4f}")
print(f"        Test RMSE : {testRmse:.4f} runs | Test MAE : {testMae:.4f} runs | Test R^2 : {testR2:.4f}")
