"""Retry only confirmed active-token rejections. Never replay an ambiguous POST."""
import time
from types import SimpleNamespace
from google.genai.errors import ClientError
import batch_track
from regrade import load,digest

_METRIC="generate_content_batch_active_concurrent_tokens"
_dispatch=batch_track.dispatch

def submit(client,store,files):
    def create(**kw):
        label=kw["config"]["display_name"]
        delay=120
        billing=0
        while True:
            try:
                return client.batches.create(**kw)
            except ClientError as exc:
                if exc.code==402 and "prepayment credits" in str(exc) and billing<12:
                    billing+=1
                    delay=900
                elif exc.code!=429 or _METRIC not in str(exc):
                    raise
            print(time.ctime(),"billing or concurrency rejection",label,"retry after",delay,flush=True)
            time.sleep(delay)
            matches=[job for job in client.batches.list() if job.display_name==label]
            if len(matches)>1:
                raise ValueError("Duplicate provider jobs")
            if matches:
                return matches[0]
            delay=min(900,2*delay)
    proxy=SimpleNamespace(batches=SimpleNamespace(create=create))
    for i in range(0,len(files),12):
        _dispatch(proxy,store,files[i:i+12])

def install():
    batch_track.dispatch=submit

