# -*- coding: utf-8 -*-
"""空间数据体检报告数据结构（Harness v2 模块 A / DAIR-564 §2.1）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

CrsVerdict = Literal["CONSISTENT", "CONTRADICTED_LIE", "MISSING", "AMBIGUOUS"]
RasterNature = Literal["CATEGORICAL", "CONTINUOUS", "BINARY_MASK", "UNKNOWN"]
ResamplingMethod = Literal["NEAREST", "BILINEAR", "CUBIC"]
DatasetKind = Literal["vector", "raster", "table"]


@dataclass
class CrsForensics:
    declared_wkid: int | None
    declared_name: str
    coord_bbox: list[float] | None  # [xmin, ymin, xmax, ymax]
    crs_verdict: CrsVerdict
    inferred_wkid: int | None  # 高置信反推 EPSG（残差 <50m）
    inferred_candidates: list[dict[str, Any]] = field(default_factory=list)
    datum_shift_suspect: bool = False  # GCJ-02/BD-09 偏移嫌疑

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "CrsForensics | None":
        if not isinstance(raw, dict):
            return None
        return cls(
            declared_wkid=raw.get("declared_wkid"),
            declared_name=str(raw.get("declared_name") or ""),
            coord_bbox=list(raw["coord_bbox"]) if isinstance(raw.get("coord_bbox"), list) else None,
            crs_verdict=raw.get("crs_verdict") or "AMBIGUOUS",
            inferred_wkid=raw.get("inferred_wkid"),
            inferred_candidates=list(raw.get("inferred_candidates") or []),
            datum_shift_suspect=bool(raw.get("datum_shift_suspect", False)),
        )


@dataclass
class TopologyForensics:
    feature_count: int
    invalid_geom_count: int
    self_intersection_count: int
    overlap_pair_count: int
    overlap_area_m2: float
    overlap_ratio: float  # overlap_area_m2 / max(sum_feature_area_m2, 1e-9)
    duplicate_key_overlap_groups: list[dict[str, Any]] = field(default_factory=list)
    multipart_count: int = 0
    sum_feature_area_m2: float = 0.0
    unioned_net_area_m2: float | None = None  # <=5000 面精算，>5000 面用 sum - overlap 估算
    duplicate_geom_overlap_area_m2: float = 0.0
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "TopologyForensics | None":
        if not isinstance(raw, dict):
            return None
        return cls(
            feature_count=int(raw.get("feature_count") or 0),
            invalid_geom_count=int(raw.get("invalid_geom_count") or 0),
            self_intersection_count=int(raw.get("self_intersection_count") or 0),
            overlap_pair_count=int(raw.get("overlap_pair_count") or 0),
            overlap_area_m2=float(raw.get("overlap_area_m2") or 0.0),
            overlap_ratio=float(raw.get("overlap_ratio") or 0.0),
            duplicate_key_overlap_groups=list(raw.get("duplicate_key_overlap_groups") or []),
            multipart_count=int(raw.get("multipart_count") or 0),
            sum_feature_area_m2=float(raw.get("sum_feature_area_m2") or 0.0),
            unioned_net_area_m2=(
                float(raw["unioned_net_area_m2"])
                if raw.get("unioned_net_area_m2") is not None
                else None
            ),
            duplicate_geom_overlap_area_m2=float(raw.get("duplicate_geom_overlap_area_m2") or 0.0),
            truncated=bool(raw.get("truncated", False)),
        )


@dataclass
class RasterForensics:
    data_nature: RasterNature
    recommended_resampling: ResamplingMethod
    dtype: str
    unique_value_count: int | None
    cell_size_native: tuple[float, float]
    cell_size_meters_at_center_lat: tuple[float, float] | None
    nodata_value: float | None
    nodata_ratio: float | None
    grid_origin_xy: tuple[float, float]
    extent: list[float]  # [xmin, ymin, xmax, ymax]，补齐 scanner.py:292
    unique_values: list[float] = field(default_factory=list)  # <=64 分类值缓存，供 V-B4 核对

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cell_size_native"] = list(self.cell_size_native)
        d["cell_size_meters_at_center_lat"] = (
            list(self.cell_size_meters_at_center_lat)
            if self.cell_size_meters_at_center_lat is not None
            else None
        )
        d["grid_origin_xy"] = list(self.grid_origin_xy)
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "RasterForensics | None":
        if not isinstance(raw, dict):
            return None
        csn = raw.get("cell_size_native") or (0.0, 0.0)
        csm = raw.get("cell_size_meters_at_center_lat")
        origin = raw.get("grid_origin_xy") or (0.0, 0.0)
        return cls(
            data_nature=raw.get("data_nature") or "UNKNOWN",
            recommended_resampling=raw.get("recommended_resampling") or "NEAREST",
            dtype=str(raw.get("dtype") or ""),
            unique_value_count=(
                int(raw["unique_value_count"])
                if raw.get("unique_value_count") is not None
                else None
            ),
            cell_size_native=(float(csn[0]), float(csn[1])) if len(csn) >= 2 else (0.0, 0.0),
            cell_size_meters_at_center_lat=(
                (float(csm[0]), float(csm[1])) if isinstance(csm, (list, tuple)) and len(csm) >= 2 else None
            ),
            nodata_value=(
                float(raw["nodata_value"]) if raw.get("nodata_value") is not None else None
            ),
            nodata_ratio=(
                float(raw["nodata_ratio"]) if raw.get("nodata_ratio") is not None else None
            ),
            grid_origin_xy=(float(origin[0]), float(origin[1])) if len(origin) >= 2 else (0.0, 0.0),
            extent=[float(v) for v in (raw.get("extent") or [])],
            unique_values=[float(v) for v in (raw.get("unique_values") or [])],
        )


@dataclass
class TableForensics:
    encoding: str
    row_count: int
    null_ratios: dict[str, float] = field(default_factory=dict)
    key_type_candidates: dict[str, str] = field(default_factory=dict)
    batch_scale_jumps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "TableForensics | None":
        if not isinstance(raw, dict):
            return None
        return cls(
            encoding=str(raw.get("encoding") or "utf-8"),
            row_count=int(raw.get("row_count") or 0),
            null_ratios=dict(raw.get("null_ratios") or {}),
            key_type_candidates=dict(raw.get("key_type_candidates") or {}),
            batch_scale_jumps=list(raw.get("batch_scale_jumps") or []),
        )


@dataclass
class DatasetForensics:
    path: str  # 相对 workspace，posix 格式
    kind: DatasetKind
    crs: CrsForensics | None = None
    topology: TopologyForensics | None = None
    raster: RasterForensics | None = None
    table: TableForensics | None = None
    alerts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "crs": self.crs.to_dict() if self.crs is not None else None,
            "topology": self.topology.to_dict() if self.topology is not None else None,
            "raster": self.raster.to_dict() if self.raster is not None else None,
            "table": self.table.to_dict() if self.table is not None else None,
            "alerts": list(self.alerts),
        }

    def catalog_summary(self) -> dict[str, Any]:
        """写入 ``DatasetRecord.extra['forensics']`` 的紧凑摘要。"""
        out: dict[str, Any] = {"kind": self.kind}
        if self.crs is not None:
            out["crs_verdict"] = self.crs.crs_verdict
            out["declared_wkid"] = self.crs.declared_wkid
            out["inferred_wkid"] = self.crs.inferred_wkid
            if self.crs.datum_shift_suspect:
                out["datum_shift_suspect"] = True
        if self.topology is not None:
            out["overlap_pair_count"] = self.topology.overlap_pair_count
            out["overlap_area_m2"] = round(self.topology.overlap_area_m2, 2)
            out["overlap_ratio"] = round(self.topology.overlap_ratio, 6)
            out["invalid_geom_count"] = self.topology.invalid_geom_count
            if self.topology.duplicate_key_overlap_groups:
                out["duplicate_key_overlap_groups"] = self.topology.duplicate_key_overlap_groups[:6]
        if self.raster is not None:
            out["raster_nature"] = self.raster.data_nature
            out["recommended_resampling"] = self.raster.recommended_resampling
            out["dtype"] = self.raster.dtype
            out["unique_value_count"] = self.raster.unique_value_count
            if self.raster.extent:
                out["extent"] = self.raster.extent
        if self.table is not None:
            out["encoding"] = self.table.encoding
            if self.table.batch_scale_jumps:
                out["batch_scale_jumps"] = self.table.batch_scale_jumps[:4]
        if self.alerts:
            out["alerts"] = self.alerts[:6]
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "DatasetForensics | None":
        if not isinstance(raw, dict):
            return None
        return cls(
            path=str(raw.get("path") or ""),
            kind=raw.get("kind") or "vector",
            crs=CrsForensics.from_dict(raw.get("crs")),
            topology=TopologyForensics.from_dict(raw.get("topology")),
            raster=RasterForensics.from_dict(raw.get("raster")),
            table=TableForensics.from_dict(raw.get("table")),
            alerts=list(raw.get("alerts") or []),
        )


@dataclass
class GeoForensicsReport:
    schema_version: str = "1.0"
    generated_at: str = ""
    elapsed_ms: int = 0
    datasets: dict[str, DatasetForensics] = field(default_factory=dict)
    cross_layer_alerts: list[dict[str, Any]] = field(default_factory=list)
    critical_alerts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "elapsed_ms": self.elapsed_ms,
            "datasets": {k: v.to_dict() for k, v in self.datasets.items()},
            "cross_layer_alerts": list(self.cross_layer_alerts),
            "critical_alerts": list(self.critical_alerts),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "GeoForensicsReport | None":
        if not isinstance(raw, dict):
            return None
        datasets: dict[str, DatasetForensics] = {}
        for key, item in (raw.get("datasets") or {}).items():
            parsed = DatasetForensics.from_dict(item)
            if parsed is not None:
                datasets[str(key)] = parsed
        return cls(
            schema_version=str(raw.get("schema_version") or "1.0"),
            generated_at=str(raw.get("generated_at") or ""),
            elapsed_ms=int(raw.get("elapsed_ms") or 0),
            datasets=datasets,
            cross_layer_alerts=list(raw.get("cross_layer_alerts") or []),
            critical_alerts=[str(x) for x in (raw.get("critical_alerts") or [])],
        )

    @classmethod
    def load(cls, path: str | Path) -> "GeoForensicsReport | None":
        target = Path(path)
        if not target.is_file():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
        except Exception:
            return None
        return cls.from_dict(data)


__all__ = [
    "CrsForensics",
    "CrsVerdict",
    "DatasetForensics",
    "DatasetKind",
    "GeoForensicsReport",
    "RasterForensics",
    "RasterNature",
    "ResamplingMethod",
    "TableForensics",
    "TopologyForensics",
]
