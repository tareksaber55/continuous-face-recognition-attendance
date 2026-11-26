import numpy as np


class KalmanFilter:

    def __init__(self):

        self.ndim = 4
        self.dt = 1.0

        self.motion_mat = np.eye(8, dtype=np.float32)
        self.motion_mat[:4, 4:] = np.eye(4, dtype=np.float32)

        self.update_mat = np.eye(4, 8, dtype=np.float32)

        self.std_weight_position = 1.0 / 20
        self.std_weight_velocity = 1.0 / 160

    def initiate(self, measurement):

        mean = np.zeros(8, dtype=np.float32)
        mean[:4] = measurement

        h = measurement[3]

        std = np.array([
            2 * self.std_weight_position * h,
            2 * self.std_weight_position * h,
            1e-2,
            2 * self.std_weight_position * h,
            10 * self.std_weight_velocity * h,
            10 * self.std_weight_velocity * h,
            1e-5,
            10 * self.std_weight_velocity * h
        ], dtype=np.float32)

        covariance = np.diag(std ** 2)

        return mean, covariance

    def predict(self, mean, covariance):

        h = mean[3]

        std_pos = [
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-2,
            self.std_weight_position * h
        ]

        std_vel = [
            self.std_weight_velocity * h,
            self.std_weight_velocity * h,
            1e-5,
            self.std_weight_velocity * h
        ]

        motion_std = np.asarray(
            std_pos + std_vel,
            dtype=np.float32
        )

        motion_cov = np.diag(motion_std ** 2)

        mean = self.motion_mat @ mean

        covariance = (
            self.motion_mat
            @ covariance
            @ self.motion_mat.T
            + motion_cov
        )

        return mean, covariance

    def multi_predict(self, means, covariances):

        if len(means) == 0:
            return means, covariances

        h = means[:, 3]

        std_pos = np.stack([
            self.std_weight_position * h,
            self.std_weight_position * h,
            np.full_like(h, 1e-2),
            self.std_weight_position * h
        ], axis=1)

        std_vel = np.stack([
            self.std_weight_velocity * h,
            self.std_weight_velocity * h,
            np.full_like(h, 1e-5),
            self.std_weight_velocity * h
        ], axis=1)

        motion_std = np.concatenate(
            [std_pos, std_vel],
            axis=1
        )

        motion_cov = np.eye(8, dtype=np.float32)[None] * (
            motion_std ** 2
        )[:, :, None]

        means = means @ self.motion_mat.T

        covariances = (
            self.motion_mat[None]
            @ covariances
            @ self.motion_mat.T[None]
            + motion_cov
        )

        return means, covariances

    def project(self, mean, covariance):

        h = mean[3]

        std = np.array([
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-1,
            self.std_weight_position * h
        ], dtype=np.float32)

        innovation_cov = (
            self.update_mat
            @ covariance
            @ self.update_mat.T
            + np.diag(std ** 2)
        )

        projected_mean = self.update_mat @ mean

        return projected_mean, innovation_cov

    def update(self, mean, covariance, measurement):

        projected_mean, innovation_cov = self.project(
            mean,
            covariance
        )

        kalman_gain = np.linalg.solve(
            innovation_cov,
            self.update_mat @ covariance
        ).T

        innovation = measurement - projected_mean

        new_mean = mean + kalman_gain @ innovation

        new_covariance = (
            covariance
            - kalman_gain
            @ innovation_cov
            @ kalman_gain.T
        )

        return new_mean, new_covariance
