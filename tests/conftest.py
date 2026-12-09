import os
import pytest

SSDSE_D = os.environ.get("SSDSE_D_PATH", r"C:\Users\omoch\Downloads\SSDSE-D-2023.xlsx")


@pytest.fixture(scope="session")
def ssdse_d():
    if not os.path.exists(SSDSE_D):
        pytest.skip("SSDSE-D-2023.xlsx がありません")
    from corrpipe.ssdse import load_ssdse_d
    return load_ssdse_d(SSDSE_D)
