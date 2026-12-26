from cdvlm.nal import drop_non_reference, list_nals, picture_sizes


def nal(nal_type, payload=b"\x80\xaa", four_byte_start=False, temporal_id=0):
    """One NAL unit with a start code; the first payload byte carries first_slice_segment_in_pic_flag."""
    head = bytes([(nal_type << 1) & 0x7E, temporal_id + 1])
    return (b"\x00" if four_byte_start else b"") + b"\x00\x00\x01" + head + payload


def stream():
    return b"".join([
        nal(32, four_byte_start=True), nal(33), nal(34),   # VPS, SPS, PPS
        nal(39), nal(20), nal(40),                         # prefix SEI, IDR picture, suffix SEI (hash)
        nal(39), nal(1), nal(40),                          # reference picture
        nal(39), nal(0, b"\x80\x11\x22"), nal(0, b"\x00\x33"), nal(40),  # non reference picture, two slices
        nal(1), nal(40),                                   # reference picture
        nal(8), nal(40),                                   # RASL_N
    ])


def test_list_nals_types_and_flags():
    nals = list_nals(stream())
    assert [n.type for n in nals] == [32, 33, 34, 39, 20, 40, 39, 1, 40, 39, 0, 0, 40, 1, 40, 8, 40]
    vcl = [n for n in nals if n.is_vcl]
    assert [n.first_slice for n in vcl] == [True, True, True, False, True, True]
    assert all(n.temporal_id == 0 for n in nals)


def test_picture_sizes_groups_slices():
    sizes = picture_sizes(list_nals(stream()))
    assert [t for t, _ in sizes] == [20, 1, 0, 1, 8]
    assert sizes[2][1] == (3 + 2 + 3) + (3 + 2 + 2)  # two slices of the non reference picture


def test_drop_non_reference():
    thin, kept, dropped = drop_non_reference(stream())
    assert (kept, dropped) == (3, 2)
    types = [n.type for n in list_nals(thin)]
    # the SEI units of the dropped pictures are gone, parameter sets stay
    assert types == [32, 33, 34, 39, 20, 40, 39, 1, 40, 1, 40]


def test_no_unit_ends_with_a_zero_byte_after_dropping():
    # 4 byte start codes everywhere: the zero byte must travel with its own unit
    s = b"".join([nal(33, four_byte_start=True), nal(34, four_byte_start=True), nal(20, four_byte_start=True),
                  nal(1, four_byte_start=True), nal(0, four_byte_start=True)])
    thin, kept, dropped = drop_non_reference(s)
    assert (kept, dropped) == (2, 1)
    assert not thin.endswith(b"\x00")
    assert thin == s[:len(thin)]


def test_drop_keeps_everything_when_all_are_reference():
    s = b"".join([nal(33), nal(34), nal(20), nal(1), nal(1)])
    thin, kept, dropped = drop_non_reference(s)
    assert thin == s and (kept, dropped) == (3, 0)
