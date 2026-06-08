"""Streamlit веб-интерфейс для системы Kirana.

Точка входа: запуск через `streamlit run src/kirana/streamlit_app.py`.
Вся логика вынесена в пакет kirana.app (config, api_client, health, ui,
main).
"""

from kirana.app.main import main

if __name__ == "__main__":
    main()
