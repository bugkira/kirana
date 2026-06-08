# conftest для core тестов
# Переопределяем create_drop_tables, чтобы пропустить её для core тестов
import pytest


@pytest.fixture(scope="session", autouse=True)
def create_drop_tables():
    """
    Переопределение фикстуры create_drop_tables для core тестов.
    Core тесты не требуют БД, поэтому просто пропускаем.
    """
    return
