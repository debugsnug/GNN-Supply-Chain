"""
npm registry and package-lock.json processor for building supply chain dependency graphs.
Supports both offline lockfile/metadata parsing and optional live npm/OSV.dev queries.
"""

from typing import Dict, List, Optional, Tuple
import json
import math
import urllib.request
import urllib.error
import numpy as np


FEATURE_NAMES = [
    "log_downloads",
    "maintainer_count",
    "account_age_days_norm",
    "days_since_last_release_norm",
    "version_major_jump",
    "version_minor_jump",
    "has_install_script",
    "has_preinstall_script",
    "network_api_calls",
    "subprocess_api_calls",
    "fs_write_calls",
    "eval_dynamic_exec",
    "code_entropy",
    "obfuscated_string_ratio",
    "dependency_count",
    "dependent_count",
    "name_typosquat_sim",
    "is_scoped_internal_like",
    "maintainer_changed_recently",
    "release_burst_score",
    "has_source_repo",
    "license_present",
    "readme_length_norm",
    "osv_known_vuln_flag",
]


class NPMProcessor:
    """Extracts 24-dim security-relevant features and dependency graphs from npm metadata."""

    NPM_REGISTRY = "https://registry.npmjs.org"
    OSV_API = "https://api.osv.dev/v1/query"

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    def fetch_package_metadata(self, package_name: str) -> Optional[Dict]:
        """Fetch package metadata from the public npm registry."""
        url = f"{self.NPM_REGISTRY}/{package_name}"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None

    def query_osv(self, package_name: str, version: Optional[str] = None) -> List[Dict]:
        """Query OSV.dev for known vulnerabilities or malicious package advisories."""
        payload = {"package": {"name": package_name, "ecosystem": "npm"}}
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
        """Convert npm registry JSON metadata into a normalized 24-dim feature vector."""
        vec = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        dist_tags = metadata.get("dist-tags", {})
        latest_ver = dist_tags.get("latest", "0.0.0")
        versions = metadata.get("versions", {})
        latest_info = versions.get(latest_ver, {}) if isinstance(versions, dict) else {}

        maintainers = metadata.get("maintainers", [])
        scripts = latest_info.get("scripts", {}) if isinstance(latest_info.get("scripts"), dict) else {}
        deps = latest_info.get("dependencies", {}) if isinstance(latest_info.get("dependencies"), dict) else {}

        vec[0] = math.log1p(max(0, dependent_count * 100)) / 15.0
        vec[1] = min(len(maintainers), 20) / 10.0
        vec[2] = 0.5  # placeholder when creation time is unavailable
        vec[3] = 0.1
        try:
            major = int(str(latest_ver).split(".")[0].lstrip("v"))
        except ValueError:
            major = 1
        vec[4] = min(major, 100) / 20.0
        vec[6] = 1.0 if ("install" in scripts or "postinstall" in scripts) else 0.0
        vec[7] = 1.0 if "preinstall" in scripts else 0.0
        vec[14] = min(len(deps), 50) / 20.0
        vec[15] = min(dependent_count, 500) / 50.0
        vec[16] = float(typosquat_sim)
        vec[20] = 1.0 if metadata.get("repository") else 0.0
        vec[21] = 1.0 if metadata.get("license") else 0.0
        vec[22] = min(len(str(metadata.get("readme", ""))), 20000) / 20000.0
        vec[23] = 1.0 if osv_vulns else 0.0
        return vec

    def parse_package_lock(self, lockfile_path: str) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Parse a local package-lock.json into (package_names, dependency_edges)."""
        with open(lockfile_path, "r", encoding="utf-8") as f:
            lock = json.load(f)

        nodes = set()
        edges: List[Tuple[str, str]] = []

        packages = lock.get("packages", {})
        if packages:
            for pkg_path, info in packages.items():
                name = info.get("name") or pkg_path.split("node_modules/")[-1] or lock.get("name", "root")
                nodes.add(name)
                for dep_name in info.get("dependencies", {}).keys():
                    nodes.add(dep_name)
                    edges.append((name, dep_name))
        else:
            deps = lock.get("dependencies", {})
            root_name = lock.get("name", "root")
            nodes.add(root_name)
            for dep_name, info in deps.items():
                nodes.add(dep_name)
                edges.append((root_name, dep_name))
                for sub_dep in info.get("requires", {}).keys():
                    nodes.add(sub_dep)
                    edges.append((dep_name, sub_dep))

        return sorted(nodes), edges
