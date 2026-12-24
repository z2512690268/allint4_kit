#!/usr/bin/env python3
"""
AllINT4 Grand Unified Interactive Live Demo Server (One-Click Zero-Dependency)
==============================================================================
Starts a local HTTP server and opens the 3-Tab Live Interactive Demo Suite:
  - Tab A: Living Pure-INT4 Embodied Creature (60fps Interactive Physics Arena
           with LIVE World-Flip, Surprise Meter, 4-bit Online Plasticity,
           In-Situ S=1 <-> S=16 Ballistic Precision Dial, & H20 Exp-S3 Curves)
  - Tab B: Pure-INT4 Reasoning Agent & Elastic 4.50b <-> 8.06b Gold Fork-Token
           Visualizer + Batch-1 vs Batch-8 Determinism + Live S=1..29 Calculator
  - Tab C: 1024-Body Chaotic Galaxy Parallel-Universe Split (1 GPU vs 4 GPUs:
           IEEE-754 FP64 19-Order Explosion vs. Positional-INT4 0.000e+00 Lock)

Usage:
  python3 serve_demo.py [--port 8765] [--no-browser]
"""

import argparse
import http.server
import os
import socketserver
import threading
import webbrowser


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Launch AllINT4 Live Interactive Demo")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    web_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(web_dir)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), QuietHandler) as httpd:
        url = f"http://127.0.0.1:{args.port}/index.html"
        print("=" * 72)
        print("  AllINT4 Grand Unified Live Demo Suite")
        print(f"  Open in browser: {url}")
        print("  Press Ctrl+C to stop.")
        print("=" * 72)
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
