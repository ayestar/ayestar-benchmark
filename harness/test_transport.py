import unittest
from unittest.mock import patch,Mock
from google.genai.errors import ClientError
import test_batch
from transport import submit
class Quota(unittest.TestCase):
    def test_rejected(self):
        case=test_batch.BatchChecks()
        case.setUp()
        self.addCleanup(case.doCleanups)
        api=Mock()

        api.batches.create.side_effect=[ClientError(429,{"error":{"message":"generate_content_batch_active_concurrent_tokens"}}),type("Result",(),dict(name="jobs/ok"))()]
        api.batches.list.return_value=[]
        with patch("transport.time.sleep"):
            submit(api,case.root,[case.path])
        self.assertEqual(api.batches.create.call_count,2)
    def test_ambiguous(self):
        case=test_batch.BatchChecks()
        case.setUp()
        self.addCleanup(case.doCleanups)
        api=Mock()
        api.batches.create.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):
            submit(api,case.root,[case.path])
        api.batches.create.assert_called_once()
