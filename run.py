from app import create_app


app = create_app()


if __name__ == "__main__":
    # Keep one stable Flask process for local Windows development. The
    # auto-reloader can replace the child process while the browser is open.
    app.run(debug=True, host="127.0.0.1", port=8000, use_reloader=False)
