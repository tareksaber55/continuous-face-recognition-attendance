import numpy as np

class KalmanFilter:
    '''
    estimates and predicts an object's bounding box position, size, and velocity across consecutive frames.
    '''
    def __init__(self):
        # 4 dimensions describe the observed bounding box.
        self.ndim = 4 
        # the time interval between two consecutive predictions.
        self.dt = 1.0 
        # state transition matrix(predicts the next state based on the current state)
        self.motion_matrix = np.eye(8,dtype=np.float32) 
        self.motion_matrix[:4,4:] = np.eye(4,dtype=np.float32)
        # converts the predicted 8-dimensional state into the 4-dimensional measurement space.
        self.update_matrix = np.eye(4,8,dtype=np.float32)
        # controls the assumed uncertainty in the bounding box position and size.
        self.std_weight_position = 1.0/20
        # controls the assumed uncertainty in velocity.
        self.std_weight_velocity = 1.0 / 160

    @staticmethod
    def to_xyah(tlbr):
        # tlbr stands for top-left, bottom-right
        x1,y1,x2,y2 = tlbr

        width = x2 - x1
        height = y2 - y1

        center_x = x1 + width / 2
        center_y = y1 + height / 2

        aspect_ratio = width / max(height,1e-6)

        return np.array(
            [center_x, center_y, aspect_ratio, height],
            dtype=np.float32
        )

    @staticmethod
    def to_tlbr(mean):
        center_x, center_y, aspect_ratio, height = mean[:4]

        width = aspect_ratio * height

        return np.array([
            center_x - width / 2,
            center_y - height / 2,
            center_x + width / 2,
            center_y + height / 2
        ], dtype=np.float32)

    def initiate(self, measurement):
        # Initially, we don't know the object's velocity because this is its first detection.
        # Therefore, we initialize everything with zeros:
        mean = np.zeros(8,dtype=np.float32)
        # We insert the detected bounding box information into the first four positions.
        mean[:4] = measurement
        # get height
        # we need the height so that we want the uncertainty to depend on the object's size
        # an error of 5 pixels might be significant for a tiny face but relatively small for a large face.
        h = measurement[3]
        # calculate the initial uncertainty for each of the 8 state variables.
        std = np.array([
            2 * self.std_weight_position * h, # x -> 2 * w_p * h
            2 * self.std_weight_position * h, # y -> 2 * w_p * h
            1e-2, # a -> 0.01
            2 * self.std_weight_position * h, # h -> 2 * w_p * h
            10 * self.std_weight_velocity * h, # vx -> 10 * w_v * h
            10 * self.std_weight_velocity * h, # vy -> 10 * w_v * h
            1e-5, # va -> 0.00001
            10 * self.std_weight_velocity * h # vh -> 10 * w_v * h
        ], dtype=np.float32)
        # covariance : represents the uncertainty associated with our state estimates.
        # Squares every standard deviation to obtain its variance.
        covariance = np.diag(std ** 2)
        '''
        everything outside the diagonal zero?
        Because initially, we assume there is no covariance between different state variables.
        In other words, we initialize their uncertainties independently.
        '''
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

        std_motion = np.array(
            std_pos + std_vel,
            dtype=np.float32
        )

        cov_motion = np.diag(std_motion**2)

        mean = self.motion_matrix @ mean # add velocity to coord , and keep velocity as it is

        covariance = (
            self.motion_matrix @ covariance @ self.motion_matrix.T
            + cov_motion
        )

        return mean , covariance

    def update(self, mean, covariance, measurement):
        h = mean[3]

        std = np.array([
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-1,
            self.std_weight_position * h
        ], dtype=np.float32)

        innovation_cov = (
            self.update_matrix @ covariance @ self.update_matrix.T
            + np.diag(std ** 2)
        )

        projected_mean = self.update_matrix @ mean

        kalman_gain = np.linalg.solve(
            innovation_cov,
            self.update_matrix @ covariance
        ).T

        innovation = measurement - projected_mean

        new_mean = mean + kalman_gain @ innovation

        # Symmetrical covariance update prevents float32 drift over long tracks
        new_covariance = (
            covariance - kalman_gain @ innovation_cov @ kalman_gain.T
        )

        return new_mean, new_covariance




        
if __name__ == "__main__":
    kf = KalmanFilter()

    # Frame 1: Initial detection [x1, y1, x2, y2]
    det1 = np.array([100, 100, 150, 200], dtype=np.float32)
    mean, cov = kf.initiate(kf.to_xyah(det1))

    # Frame 2: Predict next position
    mean, cov = kf.predict(mean, cov)

    # Frame 2: Object moved 10px right, 5px down
    det2 = np.array([110, 105, 160, 205], dtype=np.float32)
    mean, cov = kf.update(mean, cov, kf.to_xyah(det2))

    # Frame 3: Predict again (should now factor in ~10px/frame X velocity)
    mean, cov = kf.predict(mean, cov)
    print("Predicted Frame 3 TLBR:", kf.to_tlbr(mean))


    



