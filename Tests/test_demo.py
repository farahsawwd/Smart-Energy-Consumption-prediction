"""Check the Streamlit demo."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install requirements.txt for demo tests")
class DemoTests(unittest.TestCase):
    def test_sample_displays_results_and_forecast(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / "app/demo.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "288")
        self.assertEqual(app.metric[2].value, "144")
        self.assertIn("Forecast", app.metric[3].label)

    def test_upload_prompt_and_full_reference_workflow(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / "app/demo.py"), default_timeout=60).run()
        app.sidebar.selectbox[0].select("Upload CSV").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Choose a CSV" in info.value for info in app.info))
        app.sidebar.selectbox[0].select("Full reference dataset").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "19,591")


if __name__ == "__main__":
    unittest.main()
