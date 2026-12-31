"""Local, read-only comparison of registered Enterprise RAG versions."""

import sqlite3
from contextlib import closing
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import quote

DB = Path(__file__).resolve().parents[1] / "mlflow.db"
ACTIVE = "Enterprise-RAG-Cloudflare-Configuration"
OLD = "Enterprise-RAG-Configuration"


def percent(value):
    return "—" if value is None else f"{value:.2%}".replace(".", ",")


def render(db):
    rows = db.execute(
        """
        SELECT v.name, v.version, a.alias, k.value, m.value,
               f.value, r.value, (f.value+r.value)/2.0, v.status
        FROM model_versions v
        LEFT JOIN registered_model_aliases a ON a.name=v.name
          AND a.version=v.version AND a.workspace=v.workspace AND a.alias='champion'
        LEFT JOIN params k ON k.run_uuid=v.run_id AND k.key='retriever_top_k'
        LEFT JOIN params m ON m.run_uuid=v.run_id AND m.key='llm_model'
        LEFT JOIN latest_metrics f ON f.run_uuid=v.run_id
          AND f.key='faithfulness' AND f.is_nan=0
        LEFT JOIN latest_metrics r ON r.run_uuid=v.run_id
          AND r.key='answer_relevancy' AND r.is_nan=0
        WHERE v.name IN (?,?) AND v.workspace='default'
          AND v.current_stage != 'Deleted_Internal'
        ORDER BY v.name=?, a.alias IS NULL, v.version DESC
        """,
        (ACTIVE, OLD, OLD),
    )
    body = ""
    for name, version, alias, k, model, faith, relevance, avg, status in rows:
        label = "Historique" if name == OLD else "Candidat"
        if status != "READY":
            label = escape(status)
        badge = "<strong>🏆 Champion</strong>" if alias else f"<small>{label}</small>"
        url = f"http://127.0.0.1:5000/#/models/{quote(name)}/versions/{version}"
        provider = "Cloudflare" if name == ACTIVE else "Groq"
        body += f"""<tr class="{'win' if alias else ''}">
        <td><a href="{url}">Version {version}</a> {badge}</td>
        <td>{provider}<br><span>{escape(model or '—')}</span></td>
        <td>{escape(k or '—')}</td><td>{percent(faith)}</td>
        <td>{percent(relevance)}</td><td><b>{percent(avg)}</b></td></tr>"""
    return f"""<!doctype html><html lang="fr"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="refresh" content="15"><title>Enterprise RAG · Versions</title>
    <style>
    body{{background:#0a1320;color:#ecf4ff;font:16px system-ui;margin:6vw auto;
    width:92%;max-width:1320px}}header,a{{color:#74d9ff}}a{{text-decoration:none}}
    header{{font-weight:700;letter-spacing:2px}}h1{{font-size:clamp(28px,4vw,46px)}}
    div{{overflow:auto;border:1px solid #344359;border-radius:16px}}
    table{{width:100%;border-collapse:collapse;background:#111f31}}
    th,td{{padding:22px 14px;text-align:left;white-space:nowrap}}
    th,span,p{{color:#afc1d9}}th,span{{font-size:13px}}
    td{{border-top:1px solid #344359;font-variant-numeric:tabular-nums}}
    .win{{background:#103033}}strong,small{{display:inline-block;padding:5px 10px;
    border-radius:20px;background:#293a50;font-size:13px;margin-left:6px}}
    strong{{color:#062923;background:#7ce5bc}}p{{line-height:1.7}}
    </style><header>ENTERPRISE RAG · MLFLOW LOCAL</header>
    <h1>Comparaison des versions</h1>
    <div><table><thead><tr><th>Version et statut</th><th>Modèle</th><th>Top K</th>
    <th>Fidélité</th><th>Pertinence</th><th>Moyenne</th></tr></thead>
    <tbody>{body}</tbody></table></div>
    <p>Le trophée suit l’alias champion de MLflow. Chaque registre possède sa propre
    numérotation. Les versions Groq restent visibles pour mémoire.<br>
    Moyenne des deux scores RAGAS · Actualisation toutes les 15 secondes ·
    <a href="http://127.0.0.1:5000/">Ouvrir MLflow ↗</a></p></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        try:
            with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
                page = render(db).encode()
        except sqlite3.Error:
            return self.send_error(503, "MLflow local indisponible")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 5055), Handler) as server:
        print("http://127.0.0.1:5055/", flush=True)
        server.serve_forever()
