from backend.phase3 import constants as c


def test_face_indices_count():
    assert len(c.FACE_INDICES_FLAT) == 68


def test_face_indices_unique():
    assert len(set(c.FACE_INDICES_FLAT)) == 68


def test_face_indices_in_range():
    assert all(0 <= i <= 467 for i in c.FACE_INDICES_FLAT)


def test_no_iris_landmarks():
    assert not (set(c.FACE_INDICES_FLAT) & set(range(468, 478)))


def test_face_indices_order():
    expected = (
        c.FACE_LANDMARK_INDICES["eyes"]
        + c.FACE_LANDMARK_INDICES["eyebrows"]
        + c.FACE_LANDMARK_INDICES["nose"]
        + c.FACE_LANDMARK_INDICES["lips"]
        + c.FACE_LANDMARK_INDICES["jaw"]
    )
    assert c.FACE_INDICES_FLAT == expected


def test_input_dims():
    assert c.BODY_INPUT_DIM == 198
    assert c.HANDS_INPUT_DIM == 126
    assert c.FACE_INPUT_DIM == 204


def test_head_dim():
    assert c.D_MODEL % c.N_HEADS == 0
    assert c.HEAD_DIM == 32
