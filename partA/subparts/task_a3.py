import sys
import numpy as np

sys.path.append('partA/subparts')
import task_a1
import task_a2

def my_qr(A):
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    V = A.astype(float).copy()
    
    for i in range(n):
        normV = np.linalg.norm(V[:, i])
        if normV == 0.0:
            raise ValueError(f"Column {i} is linearly dependent")
            
        R[i, i] = normV
        Q[:, i] = V[:, i] / R[i, i]
        
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
            
    return Q, R


def back_substitution(R, b):
    n = len(b)
    theta = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        sumKnown = np.dot(R[i, i + 1:], theta[i + 1:])
        theta[i] = (b[i] - sumKnown) / R[i, i]
    return theta


xTrain = task_a1.xTrain
yTrain = task_a1.yTrain
xTest = task_a1.xTest
yTest = task_a1.yTest

featureNames = ['intercept'] + list(task_a1.xDf.columns)

# A.3.1 Compute thin QR decomposition
Q, R = my_qr(xTrain)

# A.3.2 Factorization verification
identityP = np.eye(xTrain.shape[1])
orthogonalityDiff = Q.T @ Q - identityP
orthogonalityErrorNorm = np.linalg.norm(orthogonalityDiff)
maxOrthViolation = np.max(np.abs(orthogonalityDiff))

reconstructionDiff = Q @ R - xTrain
reconstructionErrorNorm = np.linalg.norm(reconstructionDiff)
maxReconViolation = np.max(np.abs(reconstructionDiff))

# A.3.3 Back substitution to solve upper triangular system R theta = Q^T y
qty = Q.T @ yTrain
thetaQr = back_substitution(R, qty)

# A.3.4 Parameter parity with normal equations
thetaNormal = task_a2.thetaNormal
normDifference = np.linalg.norm(thetaQr - thetaNormal)
maxAbsDifference = np.max(np.abs(thetaQr - thetaNormal))

# A.3.5 Test set performance
yTestPredQr = xTest @ thetaQr
testResidualsQr = yTest - yTestPredQr
testRmseQr = np.sqrt(np.mean(testResidualsQr**2))
testMaeQr = np.mean(np.abs(testResidualsQr))
ssTotalTest = np.sum((yTest - np.mean(yTest))**2)
testR2Qr = 1.0 - (np.sum(testResidualsQr**2) / ssTotalTest)

print("Task A.3 Modified Gram Schmidt QR Factorization")
print(f"  A.3.1 Factorization Dimensions: Q is {Q.shape}, R is {R.shape}")

print("\n  A.3.2 Factorization Numerical Verification:")
print(f"        Frobenius norm ||Q^T Q - I||_F : {orthogonalityErrorNorm:.4e}")
print(f"        Max elementwise |Q^T Q - I|     : {maxOrthViolation:.4e}")
print(f"        Frobenius norm ||Q R - X||_F   : {reconstructionErrorNorm:.4e}")
print(f"        Max elementwise |Q R - X|       : {maxReconViolation:.4e}")

print("\n  A.3.3 Comparison Table: theta_QR vs theta_Normal:")
print(f"        {'Feature':16s} | {'theta_QR':12s} | {'theta_Normal':12s} | {'Difference':12s}")
for name, valQr, valNe in zip(featureNames, thetaQr, thetaNormal):
    diff = valQr - valNe
    print(f"        {name:16s} | {valQr:12.6f} | {valNe:12.6f} | {diff:12.4e}")

print("\n  A.3.4 Overall Parity Summary:")
print(f"        Euclidean norm difference ||theta_QR - theta_NE|| : {normDifference:.4e}")
print(f"        Maximum absolute parameter difference             : {maxAbsDifference:.4e}")

print("\n  A.3.5 Test Set Performance:")
print(f"        Test RMSE : {testRmseQr:.4f} runs | Test MAE : {testMaeQr:.4f} runs | Test R^2 : {testR2Qr:.4f}")
