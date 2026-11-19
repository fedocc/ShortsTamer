from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from subtitle_alignment import alignment, parsed_rows, propose, source_boundaries
from subtitle_cue_alignment import cue_units, propose_unit, timeline_profile
from recover_subtitle_cue_times import masked_profile
from validate_subtitle_cleanup import expected_timeline
from validate_subtitle_time_recovery import verify_repair


def xml_track(offset=0, missing=None, long=None):
    parts = ['<document>']
    for i in range(180):
        start = 10000 + i * 3000 + offset
        end = start + 2000 + (200000 if long == i else 0)
        def clock(value):
            return f'{value // 3600000:02}:{value // 60000 % 60:02}:{value // 1000 % 60:02},{value % 1000:03}'
        parts.append(f'<s><time id="T{i}S" value="{clock(start)}"/>Достаточно длинная уникальная реплика номер {i} содержит слова.')
        if missing != i:
            parts.append(f'<time id="T{i}E" value="{clock(end)}"/>')
        parts.append('</s>')
    return (''.join(parts) + '</document>').encode()


class SubtitleCueAlignmentTests(unittest.TestCase):
    def test_a_missing_end_uses_observed_start_and_neighbor_cue_boundary(self):
        sp, dp = xml_track(missing=50), xml_track(offset=-5000)
        source, donor = parsed_rows(sp), parsed_rows(dp)
        su, eligible = cue_units(sp)
        du, _ = cue_units(dp)
        profile = timeline_profile(source, donor, su, du)
        result = propose_unit(su[50], profile, su, du)
        self.assertIn(50, eligible)
        self.assertEqual((result['start_ms'], result['end_ms']), (160000, 162000))
        self.assertEqual(result['known_source_boundary'], 'start')

    def test_control_endpoints_are_absent_from_clock_support(self):
        sp, dp = xml_track(), xml_track(offset=-5000)
        su, _ = cue_units(sp)
        du, _ = cue_units(dp)
        held_out = [20, 40, 60, 80, 100, 120, 140, 160]
        profile, masked = masked_profile(parsed_rows(sp), parsed_rows(dp), su, du, held_out)
        self.assertTrue(all(row['source_unit'] not in held_out for row in profile['signatures']))
        self.assertEqual(propose_unit(masked[60], profile, masked, du)['end_ms'], 192000)

    def test_long_wrong_end_can_be_checked_against_the_next_source_start(self):
        sp, dp = xml_track(long=50), xml_track(offset=-5000)
        su, _ = cue_units(sp)
        du, _ = cue_units(dp)
        profile = timeline_profile(parsed_rows(sp), parsed_rows(dp), su, du)
        query = {**su[50], 'kind': 'missing_end', 'end_ms': None}
        self.assertEqual(propose_unit(query, profile, su, du)['end_ms'], 162000)
        query['next_start_ms'] += 200000
        self.assertIsNone(propose_unit(query, profile, su, du))

    def test_recovery_verifier_rejects_a_forged_clock_offset(self):
        sp, dp = xml_track(missing=50), xml_track(offset=-5000)
        source, donor = parsed_rows(sp), parsed_rows(dp)
        profile = alignment(source, donor)
        bounds = source_boundaries(sp)
        proposal = propose(source, donor, profile, 50, bounds[50])
        repair = {**proposal, 'ordinal': 50, 'kind': 'missing'}
        proof = {'kind': 'text', 'profile': profile, 'masked': source, 'donor': donor,
                 'bounds': bounds, 'markers': expected_timeline(dp)[3]}
        verify_repair(repair, proof, source)
        with self.assertRaisesRegex(ValueError, 'Unsupported recovery value'):
            verify_repair({**repair, 'offset_ms': repair['offset_ms'] + 5000}, proof, source)


if __name__ == '__main__':
    unittest.main()
