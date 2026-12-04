import os
import pathlib

from utils import (
    AnswerTestSpec,
    SimTester,
)

import pytest

# TODO: come up with a better solution (for this stuff)
_TMP = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ROOT = _TMP / "src" / "system_tests" / "input_files"


@pytest.mark.bpreset_cosmology
def test_cosmo_50_Mpc(simtester: SimTester, answertestspec: AnswerTestSpec):
    param_file = (
        _ROOT / "tGRAVITYSYSTEMSphericalCollapse_CorrectInputExpectCorrectOutput.txt"
    )
    rslt = simtester.exec_single_sim(
        nproc=1, param_file=param_file, override_params={"w0": 0.0}
    )

    # TODO: we need to compare the particle and gravity outputs!
    # -> there's actually a lot of subtle stuff going behind the scenes related to the
    #    fiducial-file business (I think it's essentially a custom file-format)
    assert rslt.success  # <- this is just here to temporarily silence linter
    pytest.fail("incomplete test")
