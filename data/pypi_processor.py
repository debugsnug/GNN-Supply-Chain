"""
PyPI registry and requirements processor for building supply chain dependency graphs.
Supports offline requirements parsing and optional live PyPI/OSV.dev queries.
"""

from typing import Dict, List, Optional, Tuple
import json
import re
import urllib.request
import urllib.error
import numpy as np

from data.npm_processor import FEATURE_NAMES


class PyPIProcessor:
    """Extracts 24-dim security-relevant features and dependency graphs from PyPI metadata."""

    PYPI_API = "https://pypi.org/pypi"
    OSV_API = "https://api.osv.dev/v1/query"

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    def fetch_package_metadata(self, package_name: str) -> Optional[Dict]:
        """Fetch package metadata from the PyPI JSON API."""
        url = f"{self.PYPI_API}/{package_name}/json"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None

    def query_osv(self, package_name: str, version: Optional[str] = None) -> List[Dict]:
        """Query OSV.dev for known vulnerabilities or malicious PyPI packages."""
        payload = {"package": {"name": package_name, "ecosystem": "PyPI"}}
        if version:
            payload["version"] = version
        data = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(
                self.OSV_API,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("vulns", [])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return []

    def extract_features_from_metadata(
        self,
        metadata: Dict,
        dependent_count: int = 0,
        typosquat_sim: float = 0.0,
        osv_vulns: Optional[List[Dict]] = None,
    ) -> np.ndarray:
        """Convert PyPI JSON metadata into a normalized 24-dim feature vector."""
        vec = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        info = metadata.get("info", {})
        requires_dist = info.get("requires_dist") or []
        version = info.get("version", "0.0.0")

        try:
            major = int(str(version).split(".")[0])
        except ValueError:
            major = 1

        vec[1] = 0.2 if info.get("maintainer") or info.get("author") else 0.05
        vec[4] = min(major, 100) / 20.0
        vec[14] = min(len(requires_dist), 50) / 20.0
        vec[15] = min(dependent_count, 500) / 50.0
        vec[16] = float(typosquat_sim)
        vec[20] = 1.0 if info.get("home_page") or info.get("project_urls") else 0.0
        vec[21] = 1.0 if info.get("license") else 0.0
        vec[22] = min(len(str(info.get("description", ""))), 20000) / 20000.0
        vec[23] = 1.0 if osv_vulns else 0.0
        return vec

    @staticmethod
    def parse_requirements(requirements_path: str) -> List[str]:
        """Parse package names from a requirements.txt file."""
        packages: List[str] = []
        with open(requirements_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                name = re.split(r"[=<>!~;\[]", line, maxsplit=1)[0].strip()
                if name:
                    packages.append(name)
        return packages
