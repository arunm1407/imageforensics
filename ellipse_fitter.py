"""
CustomEllipseFitter

This is a custom class for performing ellipse fitting using eigen value decomposition
of a Direct Least Squares (DLS) ellipse fitter.
All linear-algebra operations use NumPy.
"""

import numpy as np
import cv2
from typing import Tuple, Optional


class CustomEllipseFitter:
    """Custom ellipse fitter using Direct Least Squares method with eigenvalue decomposition."""

    @staticmethod
    def _invert_mat(src: np.ndarray) -> Optional[np.ndarray]:
        """Safe matrix inversion.

        Args:
            src: Source matrix to invert

        Returns:
            Inverted matrix or None if singular
        """
        if src.size == 0:
            return None
        det = np.linalg.det(src)
        if abs(det) < 1e-12:
            return None
        try:
            return np.linalg.inv(src)
        except np.linalg.LinAlgError:
            return None

    @staticmethod
    def _conic_to_ellipse(coef: np.ndarray, center_shift: Tuple[float, float],
                         scale: float) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Convert conic coefficients to ellipse parameters.

        Args:
            coef: Conic coefficients [A, B, C, D, E, F]
            center_shift: Original center before normalization
            scale: Normalization scale factor

        Returns:
            Ellipse as ((center_x, center_y), (width, height), angle) or None
        """
        A, B, C, D, E, F = coef.flatten()

        # 1) Compute center: solve [2A  B ] [cx] = [-D]
        #                          [ B 2C] [cy]   [-E]
        Qc = np.array([[2.0 * A, B],
                       [B, 2.0 * C]], dtype=np.float64)
        Vc = np.array([[-D], [-E]], dtype=np.float64)

        Qc_inv = CustomEllipseFitter._invert_mat(Qc)
        if Qc_inv is None:
            return None

        center_norm = Qc_inv @ Vc
        cx_norm, cy_norm = center_norm.flatten()

        # 2) Shifted constant term
        F_shifted = (A * cx_norm * cx_norm + B * cx_norm * cy_norm +
                    C * cy_norm * cy_norm + D * cx_norm + E * cy_norm + F)

        # 3) Quadratic form matrix for axes/eigen
        Qm = np.array([[A, B/2.0],
                       [B/2.0, C]], dtype=np.float64)

        # Eigen decomposition
        try:
            evals, evecs = np.linalg.eig(Qm)
            # Sort by descending eigenvalues
            idx = evals.argsort()[::-1]
            evals = evals[idx]
            evecs = evecs[:, idx]
        except np.linalg.LinAlgError:
            return None

        lambda0, lambda1 = evals

        # Calculate semiaxes squared
        den = -F_shifted
        if abs(lambda0) < 1e-18 or abs(lambda1) < 1e-18 or den <= 0:
            return None

        a_sq = den / lambda0
        b_sq = den / lambda1
        if a_sq < 0:
            a_sq = abs(a_sq)
        if b_sq < 0:
            b_sq = abs(b_sq)

        a_half = np.sqrt(a_sq)
        b_half = np.sqrt(b_sq)

        # Pick angle from eigenvectors
        v0 = evecs[:, 0]
        v1 = evecs[:, 1]

        if abs(lambda0) < abs(lambda1):
            angle_rad = np.arctan2(v0[1], v0[0])
        else:
            angle_rad = np.arctan2(v1[1], v1[0])
            a_half, b_half = b_half, a_half

        # De-normalize center
        center_x = cx_norm / scale + center_shift[0]
        center_y = cy_norm / scale + center_shift[1]

        # Axes: OpenCV stores size.width = major axis length
        width = 2.0 * b_half / scale
        height = 2.0 * a_half / scale

        # Angle in degrees
        angle = angle_rad * 180.0 / np.pi
        while angle < 0:
            angle += 180.0
        while angle >= 180.0:
            angle -= 180.0

        # Ensure width corresponds to angle convention
        if width > height:
            width, height = height, width
            angle += 90.0
            if angle >= 180.0:
                angle -= 180.0

        return ((center_x, center_y), (width, height), angle)

    def fit(self, contour: np.ndarray) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Fit an ellipse to a contour.

        Args:
            contour: Array of points (Nx2 or Nx1x2)

        Returns:
            Ellipse as ((center_x, center_y), (width, height), angle) or None if fitting fails
        """
        # Reshape contour if needed
        if len(contour.shape) == 3:
            contour = contour.reshape(-1, 2)

        if len(contour) < 5:
            print("Error: At least 5 points are required for ellipse fitting.")
            return None

        N = len(contour)

        # 1) Centroid & scale for normalization
        centroid = np.mean(contour, axis=0)

        s = np.sum(np.abs(contour - centroid))
        scale = 100.0 / (s if s > 1e-8 else 1e-8)

        # 2) Build design matrix D (Nx6)
        x = (contour[:, 0] - centroid[0]) * scale
        y = (contour[:, 1] - centroid[1]) * scale

        D = np.column_stack([
            x * x,
            x * y,
            y * y,
            x,
            y,
            np.ones(N)
        ])

        # Scatter matrix S = D^T * D
        S = D.T @ D

        # 3) Constraint matrix C (6x6)
        C = np.zeros((6, 6), dtype=np.float64)
        C[0, 2] = 2.0
        C[1, 1] = -1.0
        C[2, 0] = 2.0

        # 4) Partition S into blocks
        S11 = S[0:3, 0:3]
        S12 = S[0:3, 3:6]
        S21 = S[3:6, 0:3]
        S22 = S[3:6, 3:6]

        # Invert S22
        S22_inv = self._invert_mat(S22)
        if S22_inv is None:
            print("S22 is singular; ellipse fit failed.")
            return None

        # T = S11 - S12 * S22^{-1} * S21
        T = S11 - S12 @ S22_inv @ S21

        # C3 (3x3) the reduced constraint
        C3 = np.array([[0.0, 0.0, 2.0],
                       [0.0, -1.0, 0.0],
                       [2.0, 0.0, 0.0]], dtype=np.float64)

        # Invert C3
        C3_inv = self._invert_mat(C3)
        if C3_inv is None:
            print("C3 singular; cannot continue.")
            return None

        # M = C3_inv * T
        M = C3_inv @ T

        # 5) Solve eigenproblem for M (3x3)
        try:
            evals3, evecs3 = np.linalg.eig(M)
        except np.linalg.LinAlgError:
            print("Eigen decomposition (3x3) failed.")
            return None

        # Choose eigenvector q satisfying ellipse condition:
        # det(4*q0*q2 - q1^2) > 0 and eigenvalue > 0, take minimal eigenvalue
        q_vec = None
        min_val = float('inf')
        found = False

        for i in range(3):
            eigval = evals3[i]
            q_candidate = evecs3[:, i]

            q0, q1, q2 = q_candidate
            det_cond = 4.0 * q0 * q2 - q1 * q1

            if det_cond > 0 and eigval > 0:
                if eigval < min_val:
                    min_val = eigval
                    q_vec = q_candidate.copy()
                    found = True

        if not found:
            # Fallback: try to pick eigenvector with positive det
            for i in range(3):
                q_candidate = evecs3[:, i]
                q0, q1, q2 = q_candidate
                det_cond = 4.0 * q0 * q2 - q1 * q1
                if det_cond > 0:
                    q_vec = q_candidate.copy()
                    found = True
                    break

            if not found:
                print("No valid conic (ellipse) eigenvector found.")
                return None

        # 6) Compute linear part r = S22^{-1} * S21 * q
        r = S22_inv @ (S21 @ q_vec)

        # 7) Combine coefficients: coef = [q; -r]
        coef = np.concatenate([q_vec, -r]).reshape(-1, 1)

        # 8) Convert to ellipse and denormalize
        return self._conic_to_ellipse(coef, tuple(centroid), scale)