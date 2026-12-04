import os
import pathlib

from utils import (
    AnswerTestSpec,
    SimTester,
    ClassicAbsErrReqs,
    perform_answer_test,
)

import pytest

# TODO: come up with a better solution (for this stuff)
_TMP = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ROOT = _TMP / "src" / "system_tests" / "input_files"


@pytest.mark.bpreset_gravity
def test_system_collapse(simtester: SimTester, answertestspec: AnswerTestSpec):
    legacy_name = "tGRAVITYSYSTEMSphericalCollapse_CorrectInputExpectCorrectOutput"
    rslt = simtester.exec_single_sim(nproc=1, param_file=_ROOT / f"{legacy_name}.txt")
    perform_answer_test(
        actual_path=rslt.path / "1" / "1.h5.0",
        ref_path=answertestspec.answer_dir / f"{legacy_name}.h5",
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
    )
