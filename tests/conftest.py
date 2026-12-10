import torch


def pytest_sessionstart(session):
    # Small CPU matrix operations are slower with the host's large thread pool.
    torch.set_num_threads(1)
