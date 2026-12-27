"""The file that Streamlit runs:  sncov app      (or)  streamlit run src/sncov/app.py

The pages are in webapp.py, an ordinary module that can be imported and tested.
"""

if __name__ == "__main__":
    from sncov.webapp import main

    main()
