"""Self-contained HTML report (inline SVG charts + a small hover script, no external assets)."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

from ow_aim.analysis.metrics import Report
from ow_aim.analysis.sensitivity import advise
from ow_aim.analysis.tiers import LADDERS, TIERS, emblem_data_uri, grade, overall

CSS = """
.viz-root{color-scheme:dark;--page:#0e1014;--surface-1:#161920;--surface-2:#1d2129;--text-primary:#e9ecf2;
--text-secondary:#9c9c9c;--grid:#2a2f3a;--axis:#474747;--border:rgba(255,255,255,.10);
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d;--good-text:#53c556}
@media (prefers-color-scheme: light){:root:where(:not([data-theme="dark"])) .viz-root{color-scheme:light;--page:#f9f9f9;
--surface-1:#ffffff;--surface-2:#f3f4f6;--text-primary:#191919;--text-secondary:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--good-text:#006c10}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--text-primary);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:28px 28px 48px}
h1{font-size:22px;margin:0 0 4px;font-weight:650}
h2{font-size:16px;margin:0 0 2px;font-weight:600}
.sub{color:var(--text-secondary);font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:14px;padding:20px 22px;margin-top:16px}
.hero{display:grid;grid-template-columns:minmax(220px,1fr) 2.4fr;gap:16px;align-items:stretch}
.hero .big{font-size:56px;font-weight:650;line-height:1.05;margin:6px 0 4px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.tile .label{color:var(--text-secondary);font-size:12.5px}
.tile .value{font-size:22px;font-weight:600;margin-top:2px}
.tile .note{color:var(--text-secondary);font-size:11.5px;margin-top:2px}
.tips{display:grid;gap:10px;margin-top:10px}
.tip{display:flex;gap:12px;align-items:flex-start;background:var(--surface-2);border-radius:10px;padding:12px 14px}
.tip .icon{flex:0 0 auto;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:13px;color:#0b0b0b}
.tip.good .icon{background:var(--good)} .tip.improve .icon{background:var(--warning)} .tip.warn .icon{background:var(--critical);color:#fff}
.tip .kind{font-size:11.5px;color:var(--text-secondary)}
.tip b{display:block}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
svg text{fill:var(--text-secondary);font-size:11px;font-family:inherit}
svg .val{fill:var(--text-primary);font-size:11.5px;font-weight:600}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:8px 0 2px;color:var(--text-secondary);font-size:12px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:-1px}
details{margin-top:8px;color:var(--text-secondary);font-size:12.5px}
summary{cursor:pointer}
table{border-collapse:collapse;width:100%;margin-top:6px;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid)} th{color:var(--text-secondary);font-weight:600}
td{color:var(--text-primary)}
.hit{cursor:default} .hit:hover rect.mark,.hit:focus rect.mark{filter:brightness(1.25)}
.hit:hover circle.mark,.hit:focus circle.mark{stroke:var(--text-primary)}
#tt{position:fixed;pointer-events:none;background:var(--surface-2);border:1px solid var(--border);border-radius:8px;
padding:7px 10px;font-size:12px;box-shadow:0 6px 18px rgba(0,0,0,.35);display:none;z-index:9;min-width:120px}
#tt .v{font-weight:650;font-size:13px;color:var(--text-primary)} #tt .k{color:var(--text-secondary)}
.foot{color:var(--text-secondary);font-size:12px;margin-top:22px;line-height:1.6}
img[src=""]{visibility:hidden}  /* emblem files not present (they are not shipped) */
.rank{display:grid;grid-template-columns:auto 1fr;gap:26px;align-items:center}
.rank .emblem{width:150px;height:118px;object-fit:contain;filter:drop-shadow(0 6px 14px rgba(0,0,0,.45))}
.rank .tier{font-size:34px;font-weight:700;line-height:1.1;margin:4px 0 6px}
.rank .est{display:inline-block;font-size:11px;color:var(--text-secondary);border:1px solid var(--border);border-radius:999px;padding:1px 8px;margin-left:8px;vertical-align:4px}
.grades{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px}
.grade{background:var(--surface-2);border-radius:12px;padding:14px 16px;display:grid;grid-template-columns:auto 1fr;gap:12px;align-items:center}
.grade img{width:58px;height:46px;object-fit:contain}
.grade .label{color:var(--text-secondary);font-size:12.5px}
.grade .value{font-size:22px;font-weight:650;line-height:1.15}
.grade .tname{font-size:13px;font-weight:600}
.grade .note{color:var(--text-secondary);font-size:11.5px;margin-top:2px}
.ladder{display:grid;grid-template-columns:repeat(9,1fr);gap:4px;margin-top:14px;text-align:center}
.ladder div{padding:6px 2px;border-radius:8px;opacity:.45;font-size:11px;color:var(--text-secondary)}
.ladder div.on{opacity:1;background:var(--surface-2);color:var(--text-primary);font-weight:600}
.ladder img{width:100%;max-width:46px;height:34px;object-fit:contain;display:block;margin:0 auto 3px}
.focus{border-left:4px solid var(--warning)}
.focus.good{border-left-color:var(--good)}
.sens .big2{font-size:20px;font-weight:650;margin:2px 0 6px}
.kv{display:flex;gap:22px;flex-wrap:wrap;margin-top:8px;color:var(--text-secondary);font-size:12.5px}
.kv b{color:var(--text-primary);font-size:15px;display:block}
@media (max-width:760px){.hero,.grid2,.grades{grid-template-columns:1fr}.tiles{grid-template-columns:1fr 1fr}.rank{grid-template-columns:1fr}}
"""

JS = """
(function(){const tt=document.getElementById('tt');
function show(e,el){const rows=JSON.parse(el.dataset.tip);tt.replaceChildren();
 rows.forEach((r,i)=>{const d=document.createElement('div');d.className=i===0?'v':'k';d.textContent=r;tt.appendChild(d);});
 tt.style.display='block';move(e);}
function move(e){if(!e||e.clientX===undefined)return;const x=Math.min(e.clientX+14,innerWidth-tt.offsetWidth-8);
 tt.style.left=x+'px';tt.style.top=(e.clientY+14)+'px';}
document.querySelectorAll('[data-tip]').forEach(el=>{el.setAttribute('tabindex','0');
 el.addEventListener('pointerenter',e=>show(e,el));el.addEventListener('pointermove',move);
 el.addEventListener('pointerleave',()=>tt.style.display='none');
 el.addEventListener('focus',()=>{const r=el.getBoundingClientRect();show({clientX:r.right,clientY:r.top},el);});
 el.addEventListener('blur',()=>tt.style.display='none');});})();
"""


def _e(s) -> str:
    return html.escape(str(s), quote=True)


def _pct(x: Optional[float], digits: int = 0) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def _tip(*rows) -> str:
    return _e(json.dumps([str(r) for r in rows], ensure_ascii=False))


def _round_top_rect(x, y, w, h, r=4) -> str:
    """Column with a 4px rounded data-end, square at the baseline."""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} L{x:.1f},{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} L{x + w:.1f},{y + h:.1f} Z")


def column_chart(items: list[dict], ymax: float = 1.0, width: int = 470, height: int = 220, fmt=_pct) -> str:
    """items: label, value (0..ymax), tip (list). One series -> one colour, value on the cap."""
    if not items:
        return '<p class="sub">데이터가 부족해요.</p>'
    L, R, T, B = 40, 10, 22, 28
    pw, ph = width - L - R, height - T - B
    n = len(items)
    band = pw / n
    bw = min(24.0, band * 0.55)
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    for k in range(5):
        v = ymax * k / 4
        y = T + ph - ph * v / ymax
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="1"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{_e(fmt(v))}</text>')
    out.append(f'<line x1="{L}" x2="{width - R}" y1="{T + ph}" y2="{T + ph}" stroke="var(--axis)" stroke-width="1"/>')
    for i, it in enumerate(items):
        cx = L + band * (i + 0.5)
        v = max(0.0, min(ymax, it["value"]))
        h = ph * v / ymax
        x = cx - bw / 2
        y = T + ph - h
        out.append(f'<g class="hit" data-tip="{_tip(*it["tip"])}">'
                   f'<rect x="{cx - band / 2:.1f}" y="{T}" width="{band:.1f}" height="{ph}" fill="transparent"/>')
        if h > 0.5:
            out.append(f'<path class="mark" d="{_round_top_rect(x, y, bw, h)}" fill="var(--series-1)"/>')
        out.append(f'<text class="val" x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle">{_e(fmt(it["value"]))}</text>')
        out.append(f'<text x="{cx:.1f}" y="{T + ph + 17}" text-anchor="middle">{_e(it["label"])}</text></g>')
    out.append("</svg>")
    return "".join(out)


def scatter(points: list[dict], xlabel: str, ylabel: str, xmax: float, ymax: float, series: list[tuple[str, str]],
            width: int = 470, height: int = 260) -> str:
    """points: x, y, s (series index), tip. Up to 3 series (all-pairs-validated slots)."""
    if not points:
        return '<p class="sub">데이터가 부족해요.</p>'
    L, R, T, B = 64, 12, 12, 34
    pw, ph = width - L - R, height - T - B
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    for k in range(5):
        yv = ymax * k / 4
        y = T + ph - ph * k / 4
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{yv:,.0f}</text>')
        xv = xmax * k / 4
        x = L + pw * k / 4
        out.append(f'<text x="{x:.1f}" y="{T + ph + 16}" text-anchor="middle">{xv:,.0f}</text>')
    out.append(f'<line x1="{L}" x2="{width - R}" y1="{T + ph}" y2="{T + ph}" stroke="var(--axis)"/>')
    out.append(f'<text x="{L + pw / 2:.1f}" y="{height - 2}" text-anchor="middle">{_e(xlabel)}</text>')
    out.append(f'<text x="12" y="{T + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 12 {T + ph / 2:.1f})">{_e(ylabel)}</text>')  # left of the tick labels
    for p in points:
        x = L + pw * min(p["x"], xmax) / xmax
        y = T + ph - ph * min(p["y"], ymax) / ymax
        col = series[p["s"]][1]
        out.append(f'<g class="hit" data-tip="{_tip(*p["tip"])}"><circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="transparent"/>'
                   f'<circle class="mark" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="var(--surface-1)" stroke-width="2"/></g>')
    out.append("</svg>")
    legend = "".join(f'<span><i style="background:{c}"></i>{_e(n)}</span>' for n, c in series)
    return f'<div class="legend">{legend}</div>' + "".join(out)


def _table(headers: list[str], rows: list[list]) -> str:
    h = "".join(f"<th>{_e(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<details><summary>표로 보기</summary><table><tr>{h}</tr>{b}</table></details>"


def _ms(x: Optional[float]) -> str:
    return "—" if x is None else f"{x * 1000:.0f}ms"


def _grade_card(title: str, value_txt: str, g, unit_gap: str, sample_note: str) -> str:
    if g is None:
        return (f'<div class="grade"><div></div><div><div class="label">{_e(title)}</div><div class="value">{_e(value_txt)}</div>'
                f'<div class="note">표본이 적어 등급은 아직 안 매겨요 · {_e(sample_note)}</div></div></div>')
    gap = max(0.1, math.ceil(g.next_gap * 1000 - 1e-9) / 10) if g.next_gap is not None else None  # never "+0.0"
    nxt = (f"{g.next_name}까지 +{gap:.1f}{unit_gap}" if g.next_name else "최고 등급이에요")
    return (f'<div class="grade"><img src="{emblem_data_uri(g.key)}" alt="{_e(g.name)}">'
            f'<div><div class="label">{_e(title)}</div><div class="value">{_e(value_txt)}</div>'
            f'<div class="tname">{_e(g.name)}</div><div class="note">{_e(nxt)} · {_e(sample_note)}</div></div></div>')


def rank_section(s: dict, feedback: list[dict], aim_settings: Optional[dict]) -> str:
    """Overall grade + one card per graded number + the ladder + the one thing to work on first."""
    acc = grade("accuracy", s.get("accuracy"), s.get("shots"))
    head = grade("headshot_ratio", s.get("headshot_ratio"), s.get("hits"))
    first = grade("first_shot_accuracy", s.get("first_shot_accuracy"), s.get("sprays"))
    tot = overall([acc, head, first])
    if tot is None:
        top = ('<div class="card"><h2>등급</h2><div class="sub">사격이 100발 이상 쌓이면 브론즈~챔피언 등급으로 보여 드려요.</div></div>')
    else:
        idx = acc.index if acc is not None else None
        ladder = "".join(
            f'<div class="{"on" if i == idx else ""}"><img src="{emblem_data_uri(k)}" alt="{_e(n)}">{_e(n)}<br>'
            f'{"~" + format(LADDERS["accuracy"][0] * 100, ".0f") + "%" if i == 0 else format(LADDERS["accuracy"][i - 1] * 100, ".0f") + "%~"}</div>'
            for i, (k, n) in enumerate(TIERS))
        top = f"""<div class="card">
  <div class="rank"><img class="emblem" src="{emblem_data_uri(tot.key)}" alt="{_e(tot.name)}">
  <div><div class="sub">종합 에임 등급<span class="est">추정 기준</span></div>
  <div class="tier">{_e(tot.name)}</div>
  <div class="sub">명중률 {_pct(s.get('accuracy'))} · 헤드 비율 {_pct(s.get('headshot_ratio'))} · 첫 발 {_pct(s.get('first_shot_accuracy'))}
  — 명중률을 가장 크게(60%), 헤드 비율(25%)과 첫 발(15%)을 함께 반영했어요.</div></div></div>
  <div class="grades">
    {_grade_card("명중률", _pct(s.get("accuracy")), acc, "%p", f"{s.get('shots', 0):,}발 기준")}
    {_grade_card("헤드 비율 (명중 중)", _pct(s.get("headshot_ratio"), 1), head, "%p", f"명중 {s.get('hits', 0):,}발 기준")}
    {_grade_card("연사 첫 발 명중률", _pct(s.get("first_shot_accuracy")), first, "%p", f"연사 {s.get('sprays', 0)}번 기준")}
  </div>
  <div class="sub" style="margin-top:14px">명중률 등급표</div><div class="ladder">{ladder}</div>
  <details><summary>등급 기준은 어떻게 정했나요?</summary>랭크별 실제 평균은 공개된 곳이 없어서(오버버프 종료, 블리자드 통계엔 명중률 없음) 추정한 기준이에요.
  솔저: 76 평균 명중률 약 35%를 플래티넘, 상위권 약 45%를 그랜드마스터 근처로 두고 나눴어요. 헤드 비율은 평균 약 6%, 상위권 약 9%를 기준으로 했어요.
  실제 랭크와 다를 수 있어요. 적 방벽에 맞은 탄도 X가 떠서 명중률이 1~2%p 높게 나올 수 있어요.</details>
</div>"""
    # measured numbers first; tips that depend on the enemy finder never lead (it still misses enemies)
    first_tip = next((t for t in feedback if t["kind"] in ("improve", "warn") and not t.get("experimental")), None)
    graded = [(g, name) for g, name in ((acc, "명중률"), (head, "헤드 비율"), (first, "연사 첫 발 명중률")) if g is not None]
    if first_tip is None and graded:
        g, name = min(graded, key=lambda x: x[0].position)
        if g.next_name:
            gap = max(0.1, math.ceil(g.next_gap * 1000 - 1e-9) / 10)
            hint = {"명중률": "아래 '연사 순서별 명중률'에서 몇 발째부터 떨어지는지 보고, 그 전에 끊어 쏘는 연습을 해 보세요.",
                    "헤드 비율": "이동하면서 조준점을 머리 높이에 두는 습관이 가장 빨리 올려 줘요.",
                    "연사 첫 발 명중률": "쏘기 전에 조준점을 먼저 멈추고 첫 발을 쏘는 연습(연습장 정지 봇)이 좋아요."}[name]
            first_tip = {"kind": "improve", "title": f"{name}이 가장 낮은 등급이에요 ({g.name})",
                         "text": f"{g.next_name}까지 +{gap:.1f}%p. {hint}"}
    if first_tip is not None:
        focus = (f'<div class="card focus"><div class="sub">지금 제일 먼저 연습할 것</div><h2>{_e(first_tip["title"])}</h2>'
                 f'<div>{_e(first_tip["text"])}</div></div>')
    else:
        g = feedback[0] if feedback else {"title": "특별한 약점이 보이지 않아요", "text": ""}
        focus = f'<div class="card focus good"><div class="sub">한 줄 요약</div><h2>{_e(g["title"])}</h2><div>{_e(g["text"])}</div></div>'
    return top + focus + sensitivity_section(s, aim_settings)


def sensitivity_section(s: dict, aim_settings: Optional[dict]) -> str:
    sens = (aim_settings or {}).get("sensitivity")
    dpi = (aim_settings or {}).get("dpi")
    a = advise(s, sens, dpi)
    kv = []
    if a["cm360"]:
        kv.append(f'<div>지금 감도<b>{sens:g} · {dpi:g} DPI</b></div>')
        kv.append(f'<div>한 바퀴 도는 데<b>{a["cm360"]:.1f} cm</b></div>')
        kv.append(f'<div>eDPI<b>{a["edpi"]:.0f}</b></div>')
        if a["suggested"]:
            kv.append(f'<div>추천 감도<b>{a["suggested"]:g}</b></div>')
    else:
        kv.append('<div>설정 → 에임에서 게임 감도와 마우스 DPI를 넣으면 한 바퀴 거리와 추천 감도를 숫자로 알려 드려요.</div>')
    if a["overshoot_share"] is not None:
        kv.append(f'<div>플릭 뒤 되돌아오는 보정<b>{a["overshoot_share"] * 100:.0f}%</b></div>')
    return (f'<div class="card sens"><div class="sub">감도 추천 · 플릭 {s.get("flicks", 0)}번 분석</div>'
            f'<div class="big2">{_e(a["title"])}</div><div>{_e(a["text"])}</div><div class="kv">{"".join(kv)}</div>'
            '<details><summary>어떻게 판단하나요?</summary>플릭(빠르게 조준을 옮기는 동작) 직후 첫 보정이 반대 방향이면 목표를 지나친 것, '
            '같은 방향이면 모자란 거예요. 사람은 보통 조금 모자라게 멈추고 살짝 더 미는 게 자연스러워서, 되돌아오는 보정이 절반을 넘을 때만 '
            '감도를 낮추라고 해요. 바꾼 뒤엔 몇 판 해 보고 다시 분석해 비교해 보세요. 게임 설정은 앱이 건드리지 않아요.</details></div>')


def build_html(rep: Report, video_name: str, meta: Optional[dict], per_minute: list[dict],
               aim_settings: Optional[dict] = None) -> str:
    s, q = rep.summary, rep.quality
    started = (meta or {}).get("started_at")
    when = ""
    if started:
        try:
            when = datetime.fromisoformat(started).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            when = started
    dur = (meta or {}).get("duration_s")
    dur_txt = f"{int(dur // 60)}분 {int(dur % 60)}초" if dur else ""

    tiles = [
        ("헤드샷 비율", _pct(s.get("headshot_ratio")), f"명중 {s.get('hits', 0):,} 중 {s.get('headshots', 0):,}"),
        ("첫 발 명중률", _pct(s.get("first_shot_accuracy")), "연사의 첫 발"),
        ("플릭 → 첫 발", _ms(s.get("flick_to_shot_median")), "플릭이 끝나고 쏘기까지 (중간값)"),
        ("플릭 보정 횟수", "—" if s.get("flick_corrections_mean") is None else f"{s['flick_corrections_mean']:.1f}회",
         f"플릭 {s.get('flicks', 0)}번 평균 · 정착 {_ms(s.get('flick_settle_median'))}"),
        ("연사 중 적 위 조준", _pct(s.get("tracking_on_target")), "실험적 지표 (적 테두리 탐지 기반)"),
        ("반동 드리프트", "—" if s.get("recoil_drift_per10") is None else f"{s['recoil_drift_per10']:+.1f}° / 10발",
         f"제자리 연사 {s.get('recoil_sprays', 0)}회 · 참고용"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="label">{_e(a)}</div><div class="value">{_e(b)}</div><div class="note">{_e(c)}</div></div>'
        for a, b, c in tiles
    )
    kind_label = {"good": "잘하고 있어요", "improve": "개선 포인트", "warn": "주의"}
    kind_icon = {"good": "✓", "improve": "!", "warn": "!"}
    tips_html = "".join(
        f'<div class="tip {_e(t["kind"])}"><div class="icon" aria-hidden="true">{kind_icon.get(t["kind"], "•")}</div>'
        f'<div><div class="kind">{_e(kind_label.get(t["kind"], ""))}</div><b>{_e(t["title"])}</b>{_e(t["text"])}</div></div>'
        for t in rep.feedback
    )

    pos_items = [{"label": b["label"], "value": b["accuracy"], "tip": [_pct(b["accuracy"], 1), f"{b['label']} · {b['shots']}발"]}
                 for b in rep.accuracy_by_shot]
    pos_chart = column_chart(pos_items)
    pos_table = _table(["연사 순서", "사격", "명중률"], [[b["label"], b["shots"], _pct(b["accuracy"], 1)] for b in rep.accuracy_by_shot])

    min_items = [{"label": f"{m['minute']}분", "value": m["accuracy"], "tip": [_pct(m["accuracy"], 1), f"{m['minute']}분대 · {m['shots']}발 중 {m['hits']} 명중"]}
                 for m in per_minute]
    min_chart = column_chart(min_items)
    min_table = _table(["시간", "사격", "명중", "명중률"], [[f"{m['minute']}분", m["shots"], m["hits"], _pct(m["accuracy"], 1)] for m in per_minute])

    series = [("첫 발 적중", "var(--series-1)"), ("첫 발 빗나감", "var(--series-2)"), ("사격 없음", "var(--series-3)")]
    pts = []
    for f in rep.flicks:
        sidx = 2 if f["shot_hit"] is None else (0 if f["shot_hit"] else 1)
        pts.append({"x": f["amplitude"], "y": f["peak_speed"], "s": sidx,
                    "tip": [f"{f['amplitude']:.0f}° · 최고 {f['peak_speed']:.0f}°/s", series[sidx][0],
                            f"보정 {f['corrections']}회 · 정착 {f['settle'] * 1000:.0f}ms", f"{f['t0']:.1f}초"]})
    xmax = max(30.0, math.ceil(max((p["x"] for p in pts), default=30) / 30) * 30)
    ymax = max(500.0, math.ceil(max((p["y"] for p in pts), default=500) / 500) * 500)
    flick_chart = scatter(pts, "플릭 크기 (°)", "최고 속도 (°/s)", min(xmax, 180), min(ymax, 3000), series, width=960, height=300)
    flick_table = _table(["시각(초)", "크기(°)", "최고 속도(°/s)", "보정", "정착(ms)", "첫 발"],
                         [[f"{f['t0']:.1f}", f"{f['amplitude']:.0f}", f"{f['peak_speed']:.0f}", f["corrections"],
                           f"{f['settle'] * 1000:.0f}", "—" if f["shot_hit"] is None else ("적중" if f["shot_hit"] else "빗나감")]
                          for f in rep.flicks])

    eff = q.get("effective_fps")
    qrows = [
        ["OBS가 놓친 프레임", _pct(q.get("obs_drop_ratio"), 1), "5% 넘으면 시간 지표 신뢰도 하락"],
        ["게임 실제 프레임률", "—" if eff is None else f"약 {eff:.0f}fps", f"반복 프레임 {_pct(q.get('duplicate_ratio'))} 제외"],
        ["시점 회전 추정 성공", _pct(q.get("motion_ok_ratio"), 1), f"회전으로 설명되는 비율 중간값 {_pct(q.get('motion_quality'))}"],
        ["탄창 숫자 인식 일치", _pct(q.get("ocr_agreement"), 1), "연속성 보정 후 기준"],
    ]
    if q.get("analysed_ratio") is not None:
        qrows.append(["분석한 구간", _pct(q["analysed_ratio"]), "사격 전후만 분석하고 쏘지 않은 시간은 건너뜀"])
    q_html = "<table>" + "<tr><th>항목</th><th>값</th><th>설명</th></tr>" + "".join(
        "<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in qrows) + "</table>"

    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>에임 분석 · {_e(video_name)}</title><style>{CSS}</style></head>
<body class="viz-root"><div class="wrap">
<h1>에임 분석 리포트</h1>
<div class="sub">{_e(video_name)}{' · ' + _e(when) if when else ''}{' · ' + _e(dur_txt) if dur_txt else ''} · 솔저: 76</div>

{rank_section(s, rep.feedback, aim_settings)}

<div class="card"><h2>세부 지표</h2>
  <div class="sub">사격 {s.get('shots', 0):,}발 중 {s.get('hits', 0):,}발 명중 · 연사 {s.get('sprays', 0)}회 · 재장전 {s.get('reloads', 0)}회</div>
  <div class="tiles" style="margin-top:12px">{tiles_html}</div>
</div>

<div class="card"><h2>피드백</h2><div class="sub">측정값에서 나온 제안이에요.</div><div class="tips">{tips_html}</div></div>

<div class="grid2">
  <div class="card"><h2>연사 순서별 명중률</h2><div class="sub">연사 안에서 몇 번째 탄인지에 따라</div>{pos_chart}{pos_table}</div>
  <div class="card"><h2>시간대별 명중률</h2><div class="sub">1분 단위 · 10발 이상 쏜 구간만</div>{min_chart}{min_table}</div>
</div>

<div class="card"><h2>플릭</h2><div class="sub">빠르게 조준을 옮긴 순간들 · 점 하나가 플릭 하나</div>{flick_chart}{flick_table}</div>

<div class="card"><h2>데이터 품질</h2>{q_html}</div>

<div class="foot">녹화된 영상 파일만 분석했어요. 사격은 탄창 숫자 변화, 적중은 조준선 주변 히트마커(흰색 = 몸, 빨간색 = 헤드샷),
조준 움직임은 화면 회전 추정, 적 위치는 빨간 테두리 탐지로 계산해요. "실험적" 표시가 있는 지표는 적 탐지 정확도의 영향을 받아요.</div>
</div><div id="tt" role="tooltip"></div><script>{JS}</script></body></html>"""


def per_minute_accuracy(shots: list[dict], min_shots: int = 10) -> list[dict]:
    buckets: dict[int, list[dict]] = {}
    for s in shots:
        buckets.setdefault(int(s["t"] // 60), []).append(s)
    out = []
    for m in sorted(buckets):
        b = buckets[m]
        if len(b) >= min_shots:
            hits = sum(x["hit"] for x in b)
            out.append({"minute": m, "shots": len(b), "hits": hits, "accuracy": hits / len(b)})
    return out


def write_report(rep: Report, shots: list[dict], path: Path, video_name: str, meta: Optional[dict],
                 aim_settings: Optional[dict] = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_html(rep, video_name, meta, per_minute_accuracy(shots), aim_settings), encoding="utf-8")
    return path
