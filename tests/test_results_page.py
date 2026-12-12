from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json
import re
import shutil

from scripts import results_page, audit_diagnostics


class ResultsPageTests(TestCase):
    def test_self_contained_page_uses_ids_ranks_and_summary_only(self):
        page = results_page.standalone()
        self.assertNotIn('src="/', page)
        self.assertNotIn('href="/', page)
        self.assertNotIn('innerHTML', page)
        data = json.loads(re.search(r'<script type="application/json" id="snapshot">(.*?)</script>', page)[1])
        self.assertEqual(len(data["sets"]["community"]["rows"]), 110)
        self.assertEqual(data["sets"]["community"]["outside"], 45)
        self.assertGreater(data["choice"]["half_bge"], data["choice"]["content"])
        self.assertIn("content", data["sets"]["community"]["methods"])
        self.assertNotIn("content", data["sets"]["earlier"]["methods"])
        for group in data["sets"].values():
            for row in group["rows"]:
                self.assertEqual(set(row), {"id", "target", "ranks"})
                self.assertEqual(set(row["ranks"]), set(group["methods"]))
        for key in ("MiniLM", "BGE", "E5"):
            self.assertEqual(data["indexes"][key]["methods"]["exact"]["recall_at_10"], 1.)
        video = data["clips"]
        self.assertEqual(sum(video["frames"].values()), video["repeat"])
        self.assertEqual((video["repeat"], video["outside"], video["wrong"]), (26, 33, 0))
        extra = data["extra"]
        self.assertNotIn('"rows"', json.dumps(extra))
        self.assertEqual(extra["compression"]["questions"], 90)
        self.assertEqual(extra["compression"]["results"]["sq8"]["same_first"], 89)
        self.assertEqual(extra["montage"]["extension_id_and_frame_agree"], 59)
        self.assertEqual(extra["montage"]["results"]["still"]["negative"], 26)
        self.assertEqual(extra["decoder"]["one"]["unequal"], 0)

    def test_supplemental_results_require_correct_hashes(self):
        with patch.object(audit_diagnostics, "checksums", return_value={}):
            with self.assertRaisesRegex(ValueError, "supplemental evidence"):
                results_page.payload()

    def test_mismatch_refuses_to_show_stale_results(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shutil.copyfile(results_page.DATA / "hashes.json", directory / "hashes.json")
            (directory / "third-dev.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Different snapshot"):
                results_page.payload(directory)

    def test_data_cannot_break_out_of_json_block(self):
        with patch.object(results_page, "payload", return_value={"example": "</script><p>"}):
            page = results_page.standalone()
        self.assertNotIn("</script><p>", page)
        self.assertIn(r"\u003c/script\u003e", page)
