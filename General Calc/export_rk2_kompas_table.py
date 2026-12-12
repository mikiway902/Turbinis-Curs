"""Команда экспорта таблицы РК2 и прежние пути импорта."""

from modules.kompas.runtime import kompas_session
from modules.kompas.table import drawing_tables, export_table, main

__all__ = ["drawing_tables", "export_table", "kompas_session", "main"]

if __name__ == "__main__":
    main()
