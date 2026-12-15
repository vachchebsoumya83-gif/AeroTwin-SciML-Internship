
import torch


def generate_collocation_points(n_points=1000):

    lower_bound = torch.tensor([0, 0, 0, 0], dtype=torch.float32)
    upper_bound = torch.tensor([1, 1, 1, 1], dtype=torch.float32)

    points = lower_bound + (
        upper_bound - lower_bound
    ) * torch.rand(n_points, 4)

    return points.requires_grad_(True)


if __name__ == "__main__":

    points = generate_collocation_points()

    print("Collocation Points Shape:", points.shape)
    print("Sample Points:")
    print(points[:5])
