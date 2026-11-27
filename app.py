from flask import Flask, render_template, request
from main import recommend # this joins the two files

app = Flask(__name__)

@app.route("/", methods=['GET','POST'])
def home():
    results, error = None, None
    if request.method == "POST":
        results = recommend(request.form['movie'])
        if results is None:
            error = 'movie not found, please check the spelling'
        else:
            names, posters = results
            results = list(zip(names, posters))    
    return render_template('index.html', results=results, error=error)    
    
if __name__ == '__main__':
    app.run(debug=True)