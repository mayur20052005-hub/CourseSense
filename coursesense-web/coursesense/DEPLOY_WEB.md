# CourseSense web app: deploy as a static site

`index.html` is the whole app. It runs in any browser (Android, iPhone, Windows, Mac) and
can be installed to the home screen. There is no server to maintain. When it is hosted next to
`data/processed/`, it loads the pipeline results by itself and shows "Live data".

## 1. Create the results
```
pip install -r requirements-pipeline.txt
python pipeline.py
```
Put one Google Trends CSV per course in `data/raw/` first (see COURSES in `pipeline.py`).

## 1b. Build the national + global degree catalog
The static catalog in `data/degree_catalog.js` is generated from `degree_catalog.py` (the single
source of truth for genuine Indian and foreign university degree programs):
```
python build_degree_catalog.py
```
Run this whenever you add or edit a program. Only full degree pathways are allowed in the
catalog; standalone tool tags (JavaScript, Python) and location SEO phrases (engineering in
Karnataka) are rejected by the discovery filter. National references use Collegedunia, Shiksha,
NIRF, AICTE and UGC; foreign references use QS/THE-ranked university departments.

## 2. Free hosting on GitHub Pages
```
git init
git add .
git commit -m "CourseSense web app"
git branch -M main
git remote add origin https://github.com/YOUR-NAME/coursesense.git
git push -u origin main
```
Then on GitHub: Settings > Pages > Build and deployment > Deploy from a branch > main, folder / (root).
After a minute your app is at `https://YOUR-NAME.github.io/coursesense/` (HTTPS, which installing as an app needs).
Test it on your phone.

## 3. Monthly update
Download new Google Trends CSVs into `data/raw/`, push, and the workflow in `.github/workflows/` runs the
pipeline on the 2nd of each month (or run it by hand in the Actions tab). It commits the new files in
`data/processed/`, and the site shows them. For live job counts add repository secrets `ADZUNA_APP_ID`
and `ADZUNA_APP_KEY`.

## Alternative: AWS S3
Create a bucket, turn on Static website hosting, then `aws s3 sync . s3://YOUR-BUCKET --exclude ".git/*"`.
Add CloudFront in front for HTTPS (needed for installing the app). Set an AWS Budget alert.

## Install on devices
- Android and Windows (Chrome or Edge): the install icon in the address bar, or menu > Install app.
- iPhone (Safari): Share > Add to Home Screen.
- Mac: Chrome or Edge install, or Safari File > Add to Dock.

## Notes
- No data is sent to any server. The plan and weights stay on the device.
- Search interest is not the same as enrollment. College counts are approximate (Careers360, Shiksha, Collegedunia).
- Opening `index.html` by double-clicking works with sample data or the upload button. Live loading needs it to be hosted.
