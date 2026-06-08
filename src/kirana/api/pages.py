# src/kirana/api/pages.py
"""HTML-контент для корневых страниц (documentation и т.д.)."""


def get_documentation_html(mkdocs_url: str, api_title: str, api_version: str) -> str:
    """Возвращает HTML страницы документации с подставленными настройками."""
    return f"""
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Документация - {api_title}</title>
        <style>
            * {{ margin: 0; padding: 0; box-sizing: border-box; }}
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }}
            .container {{
                background: white;
                border-radius: 16px;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
                max-width: 800px;
                width: 100%;
                padding: 40px;
            }}
            h1 {{ color: #333; margin-bottom: 10px; font-size: 2.5em; }}
            .subtitle {{ color: #666; margin-bottom: 30px; font-size: 1.1em; }}
            .docs-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
                margin-top: 30px;
            }}
            .doc-card {{
                border: 2px solid #e0e0e0;
                border-radius: 12px;
                padding: 30px;
                transition: all 0.3s ease;
                text-decoration: none;
                color: inherit;
                display: block;
            }}
            .doc-card:hover {{
                border-color: #667eea;
                transform: translateY(-5px);
                box-shadow: 0 10px 30px rgba(102, 126, 234, 0.2);
            }}
            .doc-card h2 {{ color: #667eea; margin-bottom: 10px; font-size: 1.5em; }}
            .doc-card p {{ color: #666; line-height: 1.6; margin-bottom: 15px; }}
            .doc-card .icon {{ font-size: 3em; margin-bottom: 15px; }}
            .swagger-card {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }}
            .swagger-card h2, .swagger-card p {{ color: white; }}
            .mkdocs-card {{ background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; }}
            .mkdocs-card h2, .mkdocs-card p {{ color: white; }}
            .footer {{ margin-top: 40px; text-align: center; color: #999; font-size: 0.9em; }}
            .badge {{
                display: inline-block;
                background: #667eea;
                color: white;
                padding: 4px 12px;
                border-radius: 12px;
                font-size: 0.85em;
                margin-left: 10px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📚 Документация</h1>
            <p class="subtitle">Выберите тип документации для просмотра</p>
            <div class="docs-grid">
                <a href="/docs" class="doc-card swagger-card" target="_blank">
                    <div class="icon">🔍</div>
                    <h2>Swagger API Docs</h2>
                    <p>Интерактивная документация API с возможностью тестирования endpoints в реальном времени.</p>
                    <span class="badge">Автогенерация</span>
                </a>
                <a href="{mkdocs_url}" class="doc-card mkdocs-card" target="_blank">
                    <div class="icon">📖</div>
                    <h2>MkDocs</h2>
                    <p>Полная документация проекта: архитектура, модули, примеры использования и руководства.</p>
                    <span class="badge">Ручная документация</span>
                </a>
            </div>
            <div class="footer">
                <p>{api_title} v{api_version}</p>
                <p style="margin-top: 10px;">
                    <a href="/" style="color: #667eea; text-decoration: none;">← Вернуться на главную</a>
                </p>
            </div>
        </div>
    </body>
    </html>
    """
