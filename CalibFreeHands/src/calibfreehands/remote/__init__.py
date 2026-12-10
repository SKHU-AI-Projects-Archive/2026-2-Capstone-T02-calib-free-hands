"""Server and client of the remote processing: the GPU computer does the heavy work, the other one shoots and views.

Why: the demo may be given where there is no GPU. The client (the program with the camera, the guide and the result
viewer) sends a video to the server (the computer with the GPU), the server estimates the focal lengths and
reconstructs the hands, and the finished results (``.cfh`` files) come back to the client, which shows them.

  ``protocol``  - the paths, the field names and the version they agree on (stdlib only);
  ``server``    - the headless server: HTTP, a single worker (one GPU), the real estimators and the pipeline;
  ``client``    - ``RemoteClient``: what the client program calls instead of the local estimators and pipeline.

Started by ``python -m calibfreehands.server`` and ``python -m calibfreehands.client`` (see the README).
Only the standard library is used for the transport, so the client needs nothing extra.
"""
