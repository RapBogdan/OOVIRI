# OOVIRI – Ocluzia obiectelor virtuale în imagini reale folosind estimarea adâncimii

În realitatea augmentată, obiectele virtuale sunt desenate peste imagine chiar și când ar trebui ascunse în spatele unui obiect real mai apropiat. Proiectul estimează adâncimea scenei dintr-o singură imagine și decide, pixel cu pixel, ce e în față. Pentru că niciun model de adâncime nu e corect peste tot, decizia se ia prin votul a trei modele.

```
Imagine RGB → 3 modele de adâncime → aliniere în metri → vot / fuziune → ocluzie → imagine AR
```

**Echipa**
- P1: adâncime, vot, evaluare, demonstrator
- P2: compunere, ocluzie, vot, demonstrator

## Partea P1

### Ce s-a realizat

- **Cele 3 modele de adâncime rulează local, pe GPU:** Depth Anything V2 Small, MiDaS (DPT-Large) și ZoeDepth (NYU-KITTI).
- **Toate dau adâncime în metri.** ZoeDepth e metric. Depth Anything V2 și MiDaS dau disparitate relativă (fără unitate), care se aliniază la metri prin scară + offset (cele mai mici pătrate), pe adevărul NYU sau, pentru fotografii proprii, pe ZoeDepth. Pe NYU se folosește doar zona de evaluare, fără rama albă a imaginilor.
- **Corecție pentru ZoeDepth:** padding-ul implicit din Hugging Face supraestima adâncimea cu ~25%; e dezactivat.
- **Ruta C – fuziune la nivel de adâncime:** mediana per pixel a celor 3 hărți aliniate.
- **Evaluare automată** pe toate cele 654 de imagini de test NYU Depth V2: AbsRel, RMSE, δ1 și timpul pe imagine, în crop-ul Eigen (ca în articole), în două moduri de aliniere, pentru modele și pentru rutele care dau o hartă de adâncime (C, C-medie, C-pond).
- **Costul fiecărei metode:** timpul modelelor, al alinierii și al votului, pus în grafic față de IoU-ul de ocluzie.
- **Setul de date și modelele se descarcă automat** (un script pentru date, modelele la prima rulare).

### O eroare de aliniere, corectată înainte de M3

Toate imaginile NYU au o ramă albă, pe care evaluarea (crop-ul Eigen) o ignoră. Alinierea la metri (P1) o folosea însă la calculul scării și al decalajului, așa că hărțile Depth Anything V2 și MiDaS ieșeau mai slabe decât sunt. De acolo, eroarea a trecut în ponderi, în rutele de vot, în antrenarea rutei D și în evaluarea ocluziei.

| Cu aliniere pe adâncimea reală | Înainte | După |
| --- | ---: | ---: |
| AbsRel, Depth Anything V2 (0,053 în articol) | 0,086 | 0,062 |
| AbsRel, ruta C | 0,075 | 0,063 |
| IoU de ocluzie, Depth Anything V2 | 0,606 | 0,696 |
| IoU de ocluzie, ruta A | 0,628 | 0,688 |

Toate rezultatele de mai jos sunt refăcute și le înlocuiesc pe cele prezentate la M2. Nu au fost afectate ZoeDepth (nu se aliniază), hărțile fotografiilor proprii (nu au ramă), codul de ocluzie și egalitatea A = B = C.

### Rezultate (NYU Depth V2, 654 de imagini de test)

| Metodă | Aliniere | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | s/imagine |
| --- | --- | --- | --- | --- | --- |
| Depth Anything V2 | adevăr | 0,062 | 0,298 | 0,956 | 0,019 |
| MiDaS | adevăr | 0,099 | 0,441 | 0,900 | 0,032 |
| ZoeDepth | – (metric) | 0,084 | 0,332 | 0,936 | 0,067 |
| Ruta C | adevăr | 0,063 | 0,289 | 0,959 | 0,119 |
| Ruta C-medie | adevăr | 0,066 | 0,298 | 0,957 | 0,119 |
| **Ruta C-pond** | adevăr | **0,062** | **0,285** | **0,961** | 0,119 |
| Depth Anything V2 | ZoeDepth | 0,092 | 0,371 | 0,922 | 0,019 |
| MiDaS | ZoeDepth | 0,120 | 0,480 | 0,865 | 0,032 |
| Ruta C | ZoeDepth | 0,087 | 0,344 | 0,931 | 0,119 |
| Ruta C-medie | ZoeDepth | 0,091 | 0,356 | 0,924 | 0,119 |
| Ruta C-pond | ZoeDepth | 0,088 | 0,342 | 0,929 | 0,119 |

↓ mai mic e mai bine, ↑ mai mare e mai bine. Timpii sunt doar ai modelelor, măsurați pe un RTX 5090. Tabelul complet: `rezultate/adancime_nyu/adancime.csv`.

- Cu aliniere pe adevăr, **rutele sunt la nivelul celui mai bun model, Depth Anything V2**. C-pond, media ponderată cu 1 / AbsRel², e la egalitate cu el la AbsRel (0,062) și puțin mai bună la RMSE (0,285 față de 0,298 m) și la δ1 (0,961 față de 0,956). Ponderile ei sunt măsurate pe o jumătate din imagini și testate pe cealaltă.
- Cu aliniere pe ZoeDepth (cazul fără adevăr), toate rutele sunt puțin mai slabe decât ZoeDepth singur (0,087–0,091 față de 0,084): eroarea lui de scară se transmite tuturor celor trei hărți. Pe fotografii proprii, veriga slabă e alinierea.
- Față de articole: ZoeDepth are la noi AbsRel 0,084, față de 0,077 [raportat](https://arxiv.org/abs/2302.12288), iar Depth Anything V2 Small 0,062, față de [0,053](https://arxiv.org/abs/2406.09414).

### Acuratețe față de viteză

![IoU de ocluzie față de timpul pe imagine](figures/iou_viteza.png)

Timpul cuprinde modelele, alinierea la metri și votul pentru un obiect virtual (mediana pe 50 de imagini, RTX 5090). IoU vine din evaluarea ocluziei, secțiunea „Sprint 2”. Rutele A, B și C dau aceeași mască, deci sunt un singur punct; timpul lui e cel al rutei A.

- **Fără adâncime reală, ZoeDepth singur e și cel mai bun, și cel mai rapid:** IoU 0,621 în 65 ms, față de cel mult 0,613 în 141–165 ms la rutele de vot. Depth Anything V2 și MiDaS nu sunt mai rapide aici, pentru că își iau scara de la ZoeDepth, care trebuie rulat și el.
- **Cu scara de la adâncimea reală, Depth Anything V2 singur ajunge la 0,696 în 31 ms.** Cea mai bună rută, D, are 0,697 în 141 ms, deci același scor la un cost de 4,5 ori mai mare.
- **Votul în sine e ieftin:** 2–26 ms, în funcție de rută. Costul vine din rularea celor trei modele.

### Exemple

Albastru = aproape, roșu = departe; aceeași scală de culori în tot panoul.

**Când modelele sunt aproape de acord, ruta C e la nivelul celui mai bun** (AbsRel 0,037, față de 0,035–0,060 la modele):

![Panou 0036](figures/panel_0036.png)

**Mediana corectează un model care greșește:** ZoeDepth vede fereastra mult prea departe (AbsRel 0,267), ruta C rămâne aproape de adevăr (0,066):

![Panou 0003](figures/panel_0003.png)

### Rutele de vot ca hărți de adâncime

Rutele A, B și B-soft votează pe măștile de ocluzie, dar fiecare are o adâncime echivalentă: obiectul virtual e ascuns de rută exact când e mai departe decât ea. Așa le putem compara cu ruta C și cu adevărul.

- **Ruta A:** mediana celor 3 hărți, deci aceeași hartă ca ruta C.
- **Ruta B:** mediana ponderată, cu ponderile din `config/` (câte un fișier pentru fiecare fel de aliniere). Cu 3 modele și ponderi apropiate iese tot mediana.
- **Ruta B-soft:** adâncimea *D* la care votul cu încredere trece de jumătate: Σ wᵢ·σ((D − dᵢ)/τᵢ) = ½·Σ wᵢ, cu τᵢ = AbsRelᵢ·dᵢ, eroarea tipică a modelului. Un model sigur trage *D* spre el.
- **Rutele C-medie și C-pond:** media celor 3 hărți, simplă sau ponderată cu 1 / AbsRel².

Măștile obținute din aceste hărți coincid pixel cu pixel cu votul din `ooviri/voting.py`, verificat pe 5 cazuri (NYU și fotografii proprii).

Pe fotografia cu scaunul (`foto_02_scaun_fata`), rândul 1: modelele; rândul 2: adâncimea fiecărei rute:

![Rutele ca hărți de adâncime, scaunul](docs/img/rute_adancime_scaun.png)

A, B și C dau aceeași hartă. B-soft și mediile se apropie mai mult de ZoeDepth, de exemplu în colțul din spate, pentru că țin cont de toate cele trei valori, nu doar de cea din mijloc.

Pe o imagine NYU (`0036`) există adevăr, deci fiecare rută primește și AbsRel:

![Rutele ca hărți de adâncime, 0036](docs/img/rute_adancime_0036.png)

A, B și C au AbsRel 0,037, aproape de cel mai bun model (Depth Anything V2, 0,035) și sub celelalte două (0,047 și 0,060). Celelalte rute au 0,038–0,040. Pe o singură imagine diferențele nu spun mult; tabelul de mai sus e pe tot setul de test.

Ocluzia pe aceeași poză: o sferă pusă între spătar și perdea, cu hărțile corectate pe ruletă. Rândul 1: fără ocluzie și modelele; rândul 2: rutele:

![Ocluzia cu rutele de vot, scaunul](docs/img/rute_ocluzie_scaun.png)

Spătarul acoperă jumătatea stângă a sferei. Modelele ascund 47-50% din ea și se contrazic doar pe 4% din obiect, deci toate rutele dau 48%. Un caz în care modelele se contrazic mai mult, monitorul, e în Partea P2. Pe fotografii nu există mască de referință, deci nici IoU; evaluarea ocluziei pe NYU e în secțiunea „Sprint 2”.

Figurile vin din `notebooks/depth.ipynb`, care rulează tot lanțul pe o listă de imagini NYU și fotografii proprii. Notebook-ul arată acum și rutele C-medie, C-pond, E și D, pe cazuri din evaluarea ocluziei.

### Urmează

- **Articolul:** secțiunile de metodă și rezultate.

Direcții viitoare, neincluse în proiect:

- **Votanți cu scări independente:** modele care dau direct metri, de exemplu UniDepthV2 sau Depth Pro, ca votul să nu mai depindă de scara unui singur model.
- **Video:** ocluzie pe fiecare cadru, cu o adâncime stabilă între cadre. Nu avem adâncime reală pe clipuri, deci nu am putea măsura rezultatul.
- **Obiect 3D randat:** ar schimba aspectul obiectului, nu testul de ocluzie, pentru că obiectele de acum au deja relief.

## Partea P2

### Ce s-a realizat

- **Obiectul virtual e un sprite 2.5D:** un PNG cu transparență plus un relief, adică adâncimea fiecărui pixel. Trei primitive: sferă, cub, cilindru.
- **Plasare cu perspectivă:** poziție (x, y), adâncime Z și scară; mărimea în pixeli = mărimea reală × distanța focală / Z.
- **Test de ocluzie per pixel:** un pixel al obiectului e ascuns dacă adâncimea scenei e mai mică decât Z + relief. Fiecare model dă propria mască binară.
- **Rutele de vot A și B,** plus o rută nouă, B-soft (vezi „Rutele de vot”).
- **Compunere AR** și panouri comparative: fără ocluzie, fiecare model, fiecare rută.
- **Fotografii proprii:** 6 poze cu 13 puncte măsurate cu ruleta și calibrarea scării pe aceste puncte.
- **53 de teste automate** și un demo pe o scenă sintetică, care nu are nevoie de date externe.

### Rezultate pe fotografiile proprii

Hărțile de adâncime vin din `depth/`, rulat pe cele șase poze din `data/photos`: ZoeDepth dă metri, iar Depth Anything V2 și MiDaS sunt aliniate pe ZoeDepth.

**1. Scara în metri e supraestimată pe pozele noastre.** Față de punctele măsurate cu ruleta, hărțile dau cu 25% până la 85% mai mult, iar la scena de aproape, cu oglinda, peste 100%. Forma scenei e bună; greșită e scara. Cele trei modele greșesc la fel, pentru că două dintre ele moștenesc scara lui ZoeDepth.

**2. Două-trei puncte măsurate repară scara.** La `foto_02_scaun_fata`, care are trei puncte, calibrăm pe două și verificăm pe al treilea. Eroarea rămasă este de 1-2% la ZoeDepth, 3-7% la Depth Anything V2 și până la 16% la MiDaS. La ZoeDepth corecția este aproape o simplă scădere de circa 1 m. La `foto_05_usa`, cu cinci puncte, eroarea ZoeDepth la punctele de pe podea lăsate deoparte este tot de 1-2%; la tocul ușii, aflat mult mai aproape decât restul punctelor, urcă la 8%.

Măsurătorile se verifică și între ele: în `foto_05_usa`, pasul dintre liniile de gresie, dedus doar din poză, iese 0,29-0,30 m, față de 0,30 m măsurat.

**3. Pentru masca de ocluzie, rutele A, B și C dau același rezultat.** În toate cele opt cazuri de mai jos măștile lor sunt identice pixel cu pixel. Explicația este în secțiunea „Rutele de vot”. Doar B-soft diferă.

Cât din obiect este marcat ca ascuns, pe fiecare model și rută:

| Poză și caz | Depth Anything V2 | MiDaS | ZoeDepth | Rutele A, B, C | B-soft | Modelele se contrazic |
| --- | --- | --- | --- | --- | --- | --- |
| scaun din față, sferă după spătar | 48% | 50% | 47% | 48% | 48% | 4% |
| scaun din față, cub după picioare | 72% | 63% | 77% | 72% | 72% | 17% |
| scaun din lateral, sferă (necalibrat) | 0% | 16% | 0% | 0% | 0% | 16% |
| rucsac, sferă după rucsac | 16% | 14% | 19% | 16% | 18% | 6% |
| rucsac, sferă lângă perdea | 1% | 0% | 4% | 1% | 2% | 4% |
| monitor, sferă după monitor | 3% | 26% | 31% | 24% | 17% | 31% |
| ușă, sferă după toc | 53% | 55% | 56% | 55% | 55% | 3% |
| oglindă, sferă după geantă | 3% | 3% | 5% | 3% | 4% | 4% |

Pe fotografiile proprii nu există mască de referință, deci tabelul arată cât se contrazic modelele, nu cine are dreptate. Ultima coloană este partea din obiect pe care cele trei modele nu votează la fel.

Scaunul: fără ocluzie sfera apare peste spătar; cu ocluzie, spătarul o acoperă.

![Ocluzie pe fotografia cu scaunul](docs/img/foto_ocluzie_scaun.jpg)

Monitorul, un caz greu: ecranul negru lucios e văzut diferit de fiecare model. Roșu = ascuns; în harta voturilor, galben și portocaliu = modelele se contrazic.

![Voturile pe fotografia cu monitorul](docs/img/foto_voturi_monitor.jpg)

Punctele măsurate cu ruleta, cu adâncimea la care ar trebui văzute:

![Puncte de control măsurate](docs/img/foto_puncte_control.jpg)

### Rutele de vot

- **Ruta A, vot majoritar (baseline):** un pixel al obiectului e ascuns dacă cel puțin 2 din 3 modele spun așa.
- **Ruta B, vot ponderat:** ca A, dar fiecare vot cântărește cât acuratețea modelului.
- **Ruta C, fuziune la nivel de adâncime (P1):** mediana celor trei hărți, apoi un singur test de adâncime.
- **Ruta B-soft, vot ponderat cu margine (nouă):** fiecare model votează cu o încredere între 0 și 1, calculată din cât de departe e suprafața reală de cea virtuală, raportat la eroarea lui tipică.

Două observații, verificate în teste și pe fotografiile proprii:

- **B = A.** Cu trei modele și ponderi egale cu acuratețea, oricare două modele depășesc mereu al treilea, deci ruta B dă exact aceeași mască ca ruta A. Funcția `voting.same_as_majority` verifică asta pentru orice set de ponderi.
- **C = A.** Mediana a trei adâncimi este în fața obiectului exact atunci când cel puțin două dintre ele sunt în față. Deci testul pe mediană dă aceeași mască ca votul majoritar. Ruta C dă în plus o hartă de adâncime, dar pentru ocluzie nu poate diferi de A.

De aceea am adăugat ruta B-soft, în care un model foarte sigur poate depăși două modele nesigure. Este singura dintre cele patru care poate schimba masca.

### Urmează

- **Votanți cu scară proprie:** înlocuirea lui MiDaS cu un model care dă direct metri, ca modelele să nu mai moștenească scara de la ZoeDepth. Dacă se schimbă doar MiDaS, Depth Anything V2 rămâne legat de ZoeDepth: fără adâncime reală, erorile lor de scară sunt aproape identice (corelație 0,96 pe cele 654 de imagini).
- **Ruta D cu informație despre toată imaginea**, nu doar despre pixel, ca să poată alege modelul potrivit per imagine: limita superioară din evaluare arată că acolo e câștigul.
- **Reglarea rutelor B-soft și E.**
- **Margini mai curate în compunere:** rafinarea marginii după imaginea color.

## Sprint 2: evaluarea ocluziei și rutele noi de vot

Întrebarea sprintului: cât câștigă ocluzia prin vot față de un singur model și care fel de vot e cel mai bun?

### Rute care pot da altă mască decât A

Rutele B și C dau mereu masca rutei A (vezi mai sus). Pe lângă B-soft am adăugat patru rute care pot decide altfel:

- **Ruta C-medie, media adâncimilor:** ca ruta C, dar cu media în loc de mediană. Un model care vede suprafața mult mai aproape sau mult mai departe mută media, deci poate răsturna votul celorlalte două.
- **Ruta C-pond, media ponderată:** media cu ponderi 1 / AbsRel², deci modelul mai precis trage mai tare adâncimea comună.
- **Ruta E, vot pe regiuni:** zona din jurul obiectului e împărțită în regiuni mici de culoare asemănătoare (superpixeli SLIC, implementați în `ooviri/regions.py`), iar fiecare regiune decide ca întreg: e ascunsă dacă mai mult de jumătate din voturile date în ea (toate modelele, toți pixelii ei) spun „ascuns”. Marginea măștii urmează astfel marginile din fotografie.
- **Ruta D, vot învățat:** o rețea mică (două straturi ascunse de câte 32 de neuroni) decide pentru fiecare pixel al obiectului. Vede cât de în față sau în spate pune fiecare model suprafața reală față de obiect și cât se contrazic modelele, și răspunde cu probabilitatea că pixelul e ascuns. E antrenată pe imagini NYU, unde adâncimea reală dă răspunsul corect (`ooviri/learned.py`, `scripts/antreneaza_ruta_D.py`). Era extensia opțională din planul inițial.

### Metodologia

Evaluarea e în `ooviri/evaluate.py` și se rulează cu `python -m ooviri eval`.

1. **Date:** cele 654 de imagini de test NYU Depth V2, cu adâncimea Kinect ca referință.
2. **Cazuri:** pe fiecare imagine, 3 obiecte virtuale (sferă, cub, cilindru) puse în poziții aleatoare, reproductibile. Adâncimea obiectului e aleasă între cea mai apropiată și cea mai îndepărtată suprafață din jurul lui. Se păstrează doar plasările pe care referința le ascunde între 10% și 90%: un obiect complet vizibil sau complet ascuns nu spune nimic despre marginea de ocluzie. Rezultă 1962 cazuri.
3. **Masca de referință:** testul de adâncime per pixel, făcut cu adâncimea reală.
4. **Metrici**, calculate doar pe pixelii obiectului unde referința are adâncime:
   - **IoU** și **F1** ale clasei „ascuns”;
   - **IoU pe margine:** IoU numărat doar într-o fâșie de-a lungul marginii reale de ocluzie (lățimea = 4% din mărimea obiectului, minimum 2 pixeli). Modelele greșesc la margini, iar scorul pe tot obiectul e dominat de interiorul ușor.
5. **Comparația cu baseline-ul:** pentru fiecare metodă, diferența de IoU față de ruta A pe aceleași cazuri (medie ± eroare standard) și în câte cazuri e mai bună, egală sau mai slabă.
6. **„Cel mai bun model, ales per caz”** e o limită superioară: modelul cu cel mai mare IoU în fiecare caz, ales știind referința. Nu e o metodă utilizabilă; arată cât s-ar putea câștiga alegând bine modelul.
7. **De unde vine scara metrică** contează, așa că evaluarea e repetată în cinci variante, pe aceleași cazuri:
   - *varianta 1:* Depth Anything V2 și MiDaS aliniate pe ZoeDepth, fără nicio informație din adâncimea reală. E situația de pe fotografiile proprii.
   - *variantele 2–4:* fiecare model corectat separat (scară și decalaj) pe 3, 10 sau 2000 de puncte luate la întâmplare din adâncimea reală (`--calibrare K`). E echivalentul pe NYU al punctelor măsurate cu ruleta.
   - *varianta 5:* alinierea din evaluarea P1: Depth Anything V2 și MiDaS aliniate pe adâncimea reală, ZoeDepth lăsat cum e (`scripts/harti_poze.py ... --gt`).

8. **Ruta D e evaluată pe imagini pe care nu le-a văzut la antrenare.** Cele 654 de imagini sunt împărțite în două jumătăți, în blocuri alternante de câte 109 imagini consecutive (imaginile vecine din NYU arată des aceeași cameră). Rețeaua folosită pe o jumătate e antrenată doar pe cealaltă, cu alte plasări decât cele din evaluare. Ruta D a fost antrenată separat pentru variantele 1 și 5. Ponderile rutelor B, B-soft și C-pond respectă aceeași împărțire: pe fiecare jumătate se folosesc valorile măsurate pe cealaltă (`scripts/ponderi.py`).

Variantele 4 și 5 folosesc adâncimea reală la aliniere, deci sunt limite superioare, nu situații reale.

### Rezultate preliminare

IoU mediu pe 1962 cazuri. Îngroșat: cea mai bună metodă utilizabilă din fiecare variantă.

| De unde vine scara | DA V2 | MiDaS | ZoeDepth | A (= B) | B-soft | C-medie | C-pond | E | D | cel mai bun model per caz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Toate pe ZoeDepth (fără adâncime reală) | 0,612 | 0,544 | **0,621** | 0,612 | 0,612 | 0,604 | 0,613 | 0,610 | 0,612 | 0,687 |
| 2. Fiecare model corectat pe 3 puncte | 0,610 | 0,492 | 0,617 | 0,615 | 0,616 | 0,598 | **0,618** | 0,611 | – | 0,710 |
| 3. Fiecare model corectat pe 10 puncte | 0,621 | 0,511 | **0,645** | 0,628 | 0,629 | 0,612 | 0,630 | 0,625 | – | 0,730 |
| 4. Fiecare model corectat pe 2000 de puncte | 0,623 | 0,516 | **0,664** | 0,635 | 0,633 | 0,616 | 0,635 | 0,630 | – | 0,740 |
| 5. DA V2 și MiDaS aliniate pe adâncimea reală (P1), ZoeDepth neatins | 0,696 | 0,586 | 0,621 | 0,688 | 0,688 | 0,674 | 0,690 | 0,685 | **0,697** | 0,766 |

Varianta 1 în detaliu:

| Metodă | IoU | F1 | IoU pe margine | IoU față de A | mai bună / egală / mai slabă decât A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth Anything V2 | 0,612 | 0,713 | 0,414 | −0,001 ± 0,002 | 717 / 490 / 755 |
| MiDaS | 0,544 | 0,650 | 0,389 | −0,068 ± 0,004 | 403 / 378 / 1181 |
| ZoeDepth | 0,621 | 0,722 | 0,413 | +0,009 ± 0,003 | 826 / 435 / 701 |
| Ruta A · vot majoritar | 0,612 | 0,714 | 0,416 | – | 0 / 1962 / 0 |
| Ruta B · vot ponderat | 0,612 | 0,714 | 0,416 | +0,000 ± 0,000 | 0 / 1962 / 0 |
| Ruta B-soft · vot cu margine | 0,612 | 0,713 | 0,418 | −0,000 ± 0,002 | 816 / 362 / 784 |
| Ruta C-medie · media adâncimilor | 0,604 | 0,705 | 0,414 | −0,009 ± 0,002 | 753 / 356 / 853 |
| Ruta C-pond · media ponderată | 0,613 | 0,713 | 0,415 | +0,001 ± 0,002 | 824 / 348 / 790 |
| Ruta E · vot pe regiuni | 0,610 | 0,712 | 0,413 | −0,002 ± 0,000 | 637 / 381 / 944 |
| Ruta D · vot învățat | 0,612 | 0,710 | 0,392 | +0,000 ± 0,004 | 965 / 207 / 790 |
| Cel mai bun model, ales per caz | 0,687 | 0,780 | 0,480 | +0,075 ± 0,003 | 1483 / 315 / 164 |

Varianta 5 în detaliu:

| Metodă | IoU | F1 | IoU pe margine | IoU față de A | mai bună / egală / mai slabă decât A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth Anything V2 | 0,696 | 0,788 | 0,467 | +0,008 ± 0,003 | 806 / 393 / 763 |
| MiDaS | 0,586 | 0,691 | 0,412 | −0,103 ± 0,004 | 296 / 334 / 1332 |
| ZoeDepth | 0,621 | 0,722 | 0,413 | −0,067 ± 0,005 | 587 / 289 / 1086 |
| Ruta A · vot majoritar | 0,688 | 0,783 | 0,470 | – | 0 / 1962 / 0 |
| Ruta B · vot ponderat | 0,688 | 0,783 | 0,470 | +0,000 ± 0,000 | 0 / 1962 / 0 |
| Ruta B-soft · vot cu margine | 0,688 | 0,783 | 0,471 | −0,001 ± 0,002 | 926 / 202 / 834 |
| Ruta C-medie · media adâncimilor | 0,674 | 0,770 | 0,456 | −0,015 ± 0,003 | 834 / 194 / 934 |
| Ruta C-pond · media ponderată | 0,690 | 0,785 | 0,467 | +0,002 ± 0,003 | 980 / 179 / 803 |
| Ruta E · vot pe regiuni | 0,685 | 0,780 | 0,464 | −0,004 ± 0,000 | 635 / 240 / 1087 |
| Ruta D · vot învățat | 0,697 | 0,788 | 0,457 | +0,009 ± 0,004 | 1068 / 104 / 790 |
| Cel mai bun model, ales per caz | 0,766 | 0,849 | 0,539 | +0,078 ± 0,003 | 1377 / 319 / 266 |

Tabelele complete, pentru toate variantele, sunt în `rezultate/ocluzie_nyu/`.

Ce arată (în paranteze drepte: interval de 95%, din reeșantionarea imaginilor):

- **Nicio rută de vot nu bate sigur cel mai bun model, în nicio variantă.** În varianta 1, ruta A e cu 0,009 sub ZoeDepth [0,004; 0,015], iar C-pond cu 0,008 [0,003; 0,014]. În varianta 5, ruta A e cu 0,008 sub Depth Anything V2 [0,000; 0,015], iar ruta D e la egalitate cu el: +0,002 [−0,005; +0,008]. În varianta 2, C-pond are cel mai mare scor, dar la egalitate cu ZoeDepth.
- **Cel mai bun model se schimbă, votul rămâne aproape de el.** Fără adâncime reală câștigă ZoeDepth; cu ea, Depth Anything V2, iar ZoeDepth rămâne mult în urmă (0,621 față de 0,696). Rutele A, B-soft, C-pond și D sunt la cel mult 0,01 de câștigător în ambele situații. Votul te scutește deci să știi dinainte ce model e mai bun, dar nu îl depășește.
- **De ce nu câștigă votul.** În varianta 1, Depth Anything V2 și MiDaS moștenesc scara lui ZoeDepth și greșesc odată cu el. În varianta 5, un model e clar mai bun decât celelalte două, care îl trag în jos.
- **În variantele 3 și 4 ZoeDepth corectat e cel mai bun,** iar rutele A, B-soft și C-pond sunt cu 0,014–0,031 sub el.
- **Rutele cu ponderi (B-soft, C-pond) sunt la egalitate cu votul majoritar:** diferențele sunt de cel mult 0,004 în toate variantele.
- **Ruta B dă masca rutei A în toate cele 1962 cazuri**, cum arată și calculul.
- **Ruta D, învățată, nu aduce un câștig clar.** În varianta 1 are 0,612, ca votul majoritar; în varianta 5 are 0,697, cel mai mare scor, dar la egalitate cu Depth Anything V2. Per pixel nimerește 78–81% din pixeli în varianta 1 (votul majoritar: 77–79%) și 84–85% în varianta 5 (82–83%), pe imagini nevăzute la antrenare. Pe margine e mai slabă decât A. Concluzia: ce lipsește nu se vede la nivel de pixel. Greșeala unui model e mai ales o greșeală de scară pe toată imaginea, iar rețeaua vede doar pixelul.
- **Media simplă (C-medie) și votul pe regiuni (E) nu ajută:** sunt puțin sub A în toate variantele. Pe suprafețe fără textură, regiunile ies pătrate, iar marginea măștii iese în trepte.
- **Marginea e partea grea:** în varianta 1, IoU pe margine e în jur de 0,41, față de 0,61 pe tot obiectul; în varianta 5, cel mult 0,47, față de 0,70.
- **Corecția scării pe 3 puncte aproape că nu ajută** (ruta A 0,612 → 0,615, ZoeDepth 0,621 → 0,617); pe 10 puncte ajută toate metodele în afară de MiDaS. Trei puncte alese la întâmplare sunt prea puține pentru o corecție sigură; pe fotografiile proprii, punctele au fost alese la adâncimi diferite.
- **Mai e loc de câștig:** alegând la fiecare caz modelul potrivit s-ar ajunge la 0,69–0,77.

Limite:

- Ponderile se schimbă puțin de la o jumătate la alta (AbsRel la MiDaS: 0,094 și 0,105), iar scorurile rămân practic aceleași ca atunci când erau măsurate pe toate imaginile (cel mult 0,001 IoU diferență). Ambele jumătăți sunt însă din NYU; pe alte scene, ponderile potrivite pot fi altele.
- Obiectele sunt primitive, iar plasările sunt aleatoare, nu alese de un om.
- Ruta E are un singur reglaj (mărimea regiunilor), neexplorat încă.

Pe fotografiile proprii nu există mască de referință. Acolo rutele noi decid altfel decât A pe cel mult 2,3% din obiect în cazurile ușoare și pe 1,9–7,1% în cazul monitorului (`outputs/foto_real/rezumat.csv`, coloanele `*_difera_de_A`).

### Demonstratorul

`python -m ooviri gui` (sau `interfata.cmd`) deschide o fereastră în care obiectul se mută cu mouse-ul, adâncimea se schimbă cu rotița, iar tabelul din dreapta arată ce ascunde fiecare model și fiecare rută. Pe imaginile NYU apar și referința și IoU. Pe fotografiile proprii, corecția cu ruleta se poate porni și opri. Pentru o imagine nouă, cele trei modele din `depth/` rulează pe loc.

![Demonstratorul](docs/img/interfata.jpg)

## Instalare și rulare

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python scripts/download_nyu.py
```

Setul de test NYU (~1 GB) se descarcă o singură dată în `data/`. Modelele (~2,7 GB) se descarcă singure în `models/` la prima rulare.

```bash
python -m depth.run data/nyu_test --out outputs   # hărți .npy + PNG + panouri, pe un folder de imagini
python -m evaluation.run --out rezultate/adancime_nyu/adancime.csv   # evaluarea adâncimii pe 654 de imagini
python -m evaluation.grafic                       # timpul fiecărei metode și graficul IoU / viteză
jupyter notebook notebooks/depth.ipynb            # interactiv: adâncime, ocluzia cu toate rutele, rezultatele pe NYU
```

Pe fotografii proprii: un folder cu imagini JPG/PNG, fără `_depth.png` lângă ele; alinierea se face atunci pe ZoeDepth.

Ocluzia și votul (partea P2), pe fotografiile proprii:

```bash
python scripts/harti_poze.py data/photos data/depth   # hărțile celor 6 poze, cu modelele din depth/
python -m ooviri check --photo foto_02_scaun_fata --depth-dir data/depth
python -m ooviri batch --placements data/photos/plasari.json --images data/photos --depth-dir data/depth --priors config/priors.json --measurements data/photos/masuratori.json --focal35 24 --out outputs/foto_real
```

- `scripts/harti_poze.py` face aceiași pași ca `depth.run`, fără panoul desenat cu matplotlib, care pe unul dintre calculatoarele noastre e blocat de o politică Windows de control al aplicațiilor.
- `check` compară hărțile cu punctele măsurate cu ruleta și arată eroarea rămasă după calibrare.
- `batch` calibrează fiecare model pe punctele măsurate ale pozei, alege adâncimea obiectului între două repere din poză (`z_intre` în `plasari.json`) și scrie măștile, imaginile AR, panourile și `rezumat.csv`.
- `config/priors.json` conține ponderile modelelor aliniate pe ZoeDepth, măsurate pe NYU. Pe fotografii se folosesc valorile de pe toate cele 654 de imagini. Pentru hărțile aliniate pe adâncimea reală se folosește `config/priors_aliniere_gt.json`.

Evaluarea ocluziei pe NYU și demonstratorul:

```bash
python scripts/harti_poze.py data/nyu_test data/nyu_depth          # hărțile, aliniate pe ZoeDepth (varianta 1)
python scripts/harti_poze.py data/nyu_test data/nyu_depth_gt --gt  # aliniate pe adâncimea reală (varianta 5)
python scripts/ponderi.py data/nyu_depth config/priors.json        # ponderile modelelor, măsurate pe hărțile salvate
python scripts/antreneaza_ruta_D.py data/nyu_test data/nyu_depth config/ruta_D.json   # ruta D, circa 4 minute
python -m ooviri eval --images data/nyu_test --depth-dir data/nyu_depth --priors config/priors.json --ruta-d config/ruta_D.json --n 3 --out outputs/eval_ocluzie
python -m ooviri eval --images data/nyu_test --depth-dir data/nyu_depth --priors config/priors.json --n 3 --calibrare 3 --out outputs/eval_ocluzie_cal3   # la fel cu 10 și 2000 de puncte
python scripts/ponderi.py data/nyu_depth_gt config/priors_aliniere_gt.json
python scripts/antreneaza_ruta_D.py data/nyu_test data/nyu_depth_gt config/ruta_D_aliniere_gt.json
python -m ooviri eval --images data/nyu_test --depth-dir data/nyu_depth_gt --priors config/priors_aliniere_gt.json --ruta-d config/ruta_D_aliniere_gt.json --n 3 --out outputs/eval_ocluzie_gt
python -m ooviri gui                                               # demonstratorul
```

Fiecare rulare `eval` durează circa 10 minute și scrie `ocluzie_cazuri.csv` (un rând per caz și metodă) și `ocluzie_rezumat.csv`. Tabelele din `rezultate/ocluzie_nyu/` sunt copii ale acestor fișiere, făcute de mână după rulare: `ocluzie_rezumat.csv` devine `<varianta>.csv`, iar pentru varianta 1 și `ocluzie_cazuri.csv` devine `1_aliniere_pe_zoedepth_cazuri.csv`. Graficul IoU / viteză le citește de acolo.

Fără date externe și fără GPU:

```bash
python -m ooviri demo                 # scenă sintetică și modele de adâncime simulate -> outputs/demo_sintetic
python -m ooviri eval --sintetic 12   # aceeași evaluare pe scene sintetice: verifică metoda
python -m pytest -q                   # 77 de teste
```

Demo-ul sintetic verifică lanțul de prelucrare; nu este un rezultat al proiectului.

## Structură

```
depth/models.py        cele 3 modele: estimate_depth(imagine, model) -> adâncime în metri
depth/align.py         alinierea: disparitate relativă -> metri
depth/run.py           rulare pe un folder de imagini
fusion/voting.py       ruta C; rutele A, B și B-soft, din ooviri/voting.py
evaluation/metrics.py  AbsRel, RMSE, δ1 în crop-ul Eigen
evaluation/run.py      evaluarea adâncimii pe NYU test -> CSV
evaluation/grafic.py   timpul fiecărei metode și graficul IoU față de viteză
ooviri/sprite.py       obiectul virtual 2.5D: sferă, cub, cilindru
ooviri/placement.py    plasarea în imagine și plasări aleatoare reproductibile
ooviri/occlusion.py    testul de ocluzie per pixel
ooviri/voting.py       rutele A, B, B-soft și media adâncimilor (C-medie, C-pond)
ooviri/regions.py      ruta E: superpixeli SLIC și votul pe regiuni
ooviri/learned.py      ruta D: votul învățat (rețeaua se citește din config/ruta_D.json)
ooviri/metrics.py      IoU, F1 și IoU pe marginea de ocluzie
ooviri/evaluate.py     evaluarea ocluziei față de adâncimea reală
ooviri/gui.py          demonstratorul
ooviri/compose.py      imaginea AR, suprapuneri de măști, panouri
ooviri/pipeline.py     tot lanțul P2 pentru o imagine + salvarea rezultatelor
ooviri/measure.py      puncte măsurate cu ruleta și calibrarea scării
ooviri/camera.py       camera pinhole: câți pixeli are un metru la o adâncime dată
ooviri/cli.py          linia de comandă: demo, run, batch, eval, gui, check, preview, sprites, placements
ooviri/synthetic.py    scenă sintetică și modele simulate, doar pentru dezvoltare și teste
scripts/download_nyu.py  descărcarea setului de date
scripts/antreneaza_ruta_D.py  antrenarea rutei D pe NYU
scripts/ponderi.py       ponderile modelelor, pe tot setul NYU și pe jumătăți
scripts/harti_poze.py    hărțile de adâncime pentru un folder de imagini (fotografii proprii sau NYU)
tests/                 teste automate pentru partea P2 și pentru aliniere
config/priors*.json    ponderile și erorile modelelor, pentru rutele B, B-soft și C-pond (variantele 1–4 și 5)
config/ruta_D*.json    rețelele rutei D, pentru variantele 1 și 5
notebooks/depth.ipynb  tot lanțul, interactiv, pe imaginile din lista IMAGINI
figures/, docs/img/    imaginile din README
rezultate/adancime_nyu/ tabelul evaluării adâncimii pe NYU
rezultate/ocluzie_nyu/ tabelele evaluării ocluziei pe NYU, pentru cele cinci variante
rezultate/viteza_nyu.csv  IoU și timpul pe imagine, datele graficului
data/photos/           fotografiile proprii, măsurătorile și plasările (în Git)
data/, models/, outputs/  locale, ignorate de Git
```

## Date și modele

- Date: [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html), subsetul de test (654 de imagini), preluat din [sayakpaul/nyu_depth_v2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2) (split `validation`).
- Fotografii proprii: șase poze de interior, cu puncte măsurate cu ruleta. Detalii în [data/photos/README.md](data/photos/README.md).
- Modele (Hugging Face): [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), [MiDaS DPT-Large](https://huggingface.co/Intel/dpt-large), [ZoeDepth NYU-KITTI](https://huggingface.co/Intel/zoedepth-nyu-kitti).
- Între P1 și P2 trece, pentru fiecare imagine și fiecare model, o hartă `float32`, în metri, la rezoluția imaginii: `<id>_<model>.npy`. Detalii în [data/README.md](data/README.md).
