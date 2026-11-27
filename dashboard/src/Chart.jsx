import React, { useEffect, useRef } from "react";
import * as d3 from "d3";

// Forecast chart: actual vs point forecast, p90/p99 buffer bands, last-run baseline.
export default function Chart({ points, capacity, width = 1000, height = 340 }) {
  const ref = useRef(null);
  useEffect(() => {
    const m = { t: 10, r: 16, b: 26, l: 46 };
    const svg = d3.select(ref.current);
    svg.selectAll("*").remove();
    if (!points?.length) return;
    const d = points.map((p) => ({ ...p, t: new Date(p.ts) }));
    const x = d3.scaleTime().domain(d3.extent(d, (p) => p.t)).range([m.l, width - m.r]);
    const ymax = d3.max(d, (p) => Math.max(p.p99, p.actual)) * 1.05;
    const y = d3.scaleLinear().domain([0, ymax]).nice().range([height - m.b, m.t]);
    const area = (lo, hi) => d3.area().x((p) => x(p.t)).y0(lo).y1(hi).curve(d3.curveMonotoneX);
    svg.append("path").datum(d).attr("fill", "var(--band99)").attr("d", area(() => y(0), (p) => y(p.p99)));
    svg.append("path").datum(d).attr("fill", "var(--band90)").attr("d", area(() => y(0), (p) => y(p.p90)));
    const line = (k) => d3.line().x((p) => x(p.t)).y((p) => y(p[k])).curve(d3.curveMonotoneX);
    const stroke = (k, c, w, dash) =>
      svg.append("path").datum(d).attr("fill", "none").attr("stroke", c).attr("stroke-width", w)
        .attr("stroke-dasharray", dash || null).attr("d", line(k));
    stroke("base", "var(--base)", 1.2, "4 3");
    stroke("pred", "var(--pred)", 1.8);
    stroke("actual", "var(--actual)", 1.2);
    // misses: actuals above the p99 buffer
    svg.selectAll("circle").data(d.filter((p) => p.actual > p.p99)).join("circle")
      .attr("cx", (p) => x(p.t)).attr("cy", (p) => y(p.actual)).attr("r", 4).attr("fill", "var(--bad)");
    if (capacity) {
      svg.append("line").attr("x1", m.l).attr("x2", width - m.r).attr("y1", y(capacity)).attr("y2", y(capacity))
        .attr("stroke", "var(--bad)").attr("stroke-dasharray", "2 4");
      svg.append("text").attr("x", width - m.r - 4).attr("y", y(capacity) - 4).attr("text-anchor", "end").text("provisioned");
    }
    svg.append("g").attr("transform", `translate(0,${height - m.b})`).call(d3.axisBottom(x).ticks(7).tickSizeOuter(0));
    svg.append("g").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6));
  }, [points, capacity, width, height]);
  return <svg ref={ref} width={width} height={height} role="img" aria-label="Forecast with p90 and p99 buffers" />;
}
