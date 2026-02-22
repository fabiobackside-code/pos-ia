import * as tf from '@tensorflow/tfjs';

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential()

    // Primeira camada da rede:
    // entrada de  12 posições (2 termicos + 3 habitat + 2 voa + 2 categorias alimentacao + 3 numero de patas) = total de 12 características (features)

    // 80 neuronios = aqui coloquei tudo isso, pq tem muita base de treino
    // quanto mais neuronios, mais complexidade a rede pode aprender
    //com mais processamento ela vai usar

    // A ReLU age como um filtro:
    // É como se ela deixasse somente os dados interessantes seguirem viagem na rede
    /// Se a informação chegou nesse neuronio é positiva, passa para frente!
    // se for zero ou negativa, pode jogar fora, nao vai servir para nada
    model.add(tf.layers.dense({ inputShape: [12], units: 80, activation: 'relu' }))

    // Saída: 5 neuronios
    // um para cada classe (mamíferos, repteis, aves, anfíbios, peixes)

    // activation: softmax normaliza a saida em probabilidades
    model.add(tf.layers.dense({ units: 5, activation: 'softmax' }))
 
    // Compilando o modelo
    // optimizer Adam ( Adaptive Moment Estimation)
    // é um treinador pessoal moderno para redes neurais:
    // ajusta os pesos de forma eficiente e inteligente
    // aprender com historico de erros e acertos

    // loss: categoricalCrossentropy
    // Ele compara o que o modelo "acha" (os scores de cada categoria)
    // com a resposta certa
    // a categoria mamíferos será sempre [1, 0, 0, 0, 0]
    // a categoria repteis será sempre [0, 1, 0, 0, 0]
    // a categoria aves será sempre [0, 0, 1, 0, 0]
    // a categoria anfíbios será sempre [0, 0, 0, 1, 0]
    // a categoria peixes será sempre [0, 0, 0, 0, 1]
    
    // quanto mais distante da previsão do modelo da resposta correta
    // maior o erro (loss)
    // Exemplo classico: classificação de imagens, recomendação, categorização de
    // usuário
    // qualquer coisa em que a resposta certa é "apenas uma entre várias possíveis"

    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    })

    // Treinamento do modelo
    // verbose: desabilita o log interno (e usa só callback)
    // epochs: quantidade de veses que vai rodar no dataset
    // shuffle: embaralha os dados, para evitar viés
    await model.fit(
        inputXs,
        outputYs,
        {
            verbose: 0,
            epochs: 200,
            shuffle: true,
            callbacks: {
                // onEpochEnd: (epoch, log) => console.log(
                //     `Epoch: ${epoch}: loss = ${log.loss}`
                // )
            }
        }
    )

    return model
}

async function predict(model, animais) {
    // transformar o array js para o tensor (tfjs)
    const tfInput = tf.tensor2d(animais)

    // Faz a predição (output será um vetor de  5 probabilidades)
    const pred = model.predict(tfInput)
    const predArray = await pred.array()
    return predArray[0].map((prob, index) => ({ prob, index }))
}
// Exemplo de animais para treino (cada animal com termica, habitat, numero de patas , voa , categoria alimentacao)
// const animais = [
//     { nome: "Onça", térmica: "Endototérmica", habitat: "Terrestre", patas: 4, voa: não, categoria: "carnívoro" },
//     { nome: "Cobra", térmica: "Ectotérmica", habitat: "Terrestre", patas: 0, voa: não, categoria: "carnívoro" },
//     { nome: "Águia", térmica: "Endototérmica", habitat: "Aéreo", patas: 2, voa: sim, categoria: "carnívoro" },
//     { nome: "Tubarão", térmica: "Ectotérmica", habitat: "Aquático", patas: 0, voa: não, categoria: "carnívoro" },
//     { nome: "Sapo", térmica: "Ectotérmica", habitat: "Aquático", patas: 4, voa: não, categoria: "carnívoro" },
//     { nome: "Cavalo", térmica: "Endototérmica", habitat: "Terrestre", patas: 4, voa: não, categoria: "herbívoro" },
//     { nome: "Vaca", térmica: "Endototérmica", habitat: "Terrestre", patas: 4, voa: não, categoria: "herbívoro" },
//     { nome: "Coelho", térmica: "Endototérmica", habitat: "Terrestre", patas: 4, voa: não, categoria: "herbívoro" },
//     { nome: "Pomba", térmica: "Endototérmica", habitat: "Aéreo", patas: 2, voa: sim, categoria: "herbívoro" },
//     { nome: "Tartaruga", térmica: "Ectotérmica", habitat: "Terrestre", patas: 4, voa: não, categoria: "herbívoro" },
//     { nome: "Jacaré", térmica: "Ectotérmica", habitat: "Aquático", patas: 4, voa: não, categoria: "carnívoro" }, 
//     { nome: "Salamandra", térmica: "Ectotérmica", habitat: "Aquático", patas: 4, voa: não, categoria: "carnívoro" },
//     { nome: "Axolote", térmica: "Ectotérmica", habitat: "Aquático", patas: 4, voa: não, categoria: "carnívoro" },  
//     { nome: "Bagre", térmica: "Ectotérmica", habitat: "Aquático", patas: 0, voa: não, categoria: "carnívoro" },    
//   
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [térmica_endotérmica, térmica_ectotérmica, habitat_terrestre, habitat_aéreo, habitat_aquático, patas_0, patas_2, patas_4, voa_sim, voa_não, categoria_carnívoro, categoria_herbívoro]
// const tensorAnimais = [
//     [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0], // Onça
//     [0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0], // Cobra
//     [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0], // Águia
//     [0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], // Tubarão
//     [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Sapo
//     [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Cavalo
//     [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Vaca
//     [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Coelho
//     [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1], // Pomba
//     [0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Tartaruga
//     [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Jacaré
//     [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Salamandra
//     [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Axolote
//     [0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], // Bagre
//    
// ]


// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorAnimaisNormalizado corresponde ao dataset de entrada do modelo.
const tensorAnimaisNormalizado = [
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0], // Onça
    [0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0], // Cobra
    [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0], // Águia
    [0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], // Tubarão
    [0, 1, 0, 0, 1 ,0, 0, 1, 0, 1, 1, 0], // Sapo
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Cavalo
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Vaca
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Coelho
    [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1], // Pomba
    [0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1], // Tartaruga
    [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Jacaré
    [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Salamandra
    [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], // Axolote
    [0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], // Bagre
]

// Labels das categorias a serem previstas (one-hot encoded)
// [mamíferos, repteis, aves, anfíbios, peixes]
const labelsNomes = ["mamíferos", "repteis", "aves", "anfíbios", "peixes"]; // Ordem dos labels

const tensorLabels = [
    [1, 0, 0, 0, 0], // mamíferos - Onça
    [0, 1, 0, 0, 0], // repteis - Cobra
    [0, 0, 1, 0, 0], // aves - Águia
    [0, 0, 0, 0, 1], // peixes - Tubarão
    [0, 0, 0, 1, 0], // anfíbios - Sapo
    [1, 0, 0, 0, 0], // mamíferos - Cavalo
    [1, 0, 0, 0, 0], // mamíferos - Vaca
    [1, 0, 0, 0, 0], // mamíferos - Coelho
    [0, 0, 1, 0, 0], // aves - Pomba
    [0, 1, 0, 0, 0], // repteis - Tartaruga
    [0, 1, 0, 0, 0], // repteis - Jacaré
    [0, 0, 0, 1, 0], // anfíbios - Salamandra
    [0, 0, 0, 1, 0], // anfíbios - Axolote
    [0, 0, 0, 0, 1], // peixes - Bagre
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorAnimaisNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

// quanto mais dado melhor!
// assim o algoritmo consegue entender melhor os padrões complexos
// dos dados
const model = await trainModel(inputXs, outputYs)

const animal1 = { nome: 'Pantera', térmica: "Endototérmica", habitat: "Terrestre", patas: 4, voa: "não", categoria: "carnívoro" }

const animal2 = { nome: 'Urubu', térmica: "Endototérmica", habitat: "Aéreo", patas: 2, voa: "sim", categoria: "carnívoro" }

const animal3 = { nome: 'Crocodilo', térmica: "Ectotérmica", habitat: "Terrestre", patas: 4, voa: "não", categoria: "carnívoro" }

const animal4 = { nome: 'Arraia', térmica: "Ectotérmica", habitat: "Aquatico", patas: 0, voa: "não", categoria: "carnívoro" }

const animal5 = { nome: 'Rã', térmica: "Ectotérmica", habitat: "Aquatico", patas: 4, voa: "não", categoria: "carnívoro" }

// Normalizando um animal novo usando o mesmo padrão do treino
// Exemplo: térmica_endotérmica = 1, térmica_ectotérmica = 0, habitat_terrestre = 1, habitat_aéreo = 0, habitat_aquático = 0, patas_0 = 0, patas_2 = 0, patas_4 = 1, voa_sim = 0, voa_não = 1, categoria_carnívoro = 1, categoria_herbívoro = 0

const animalTensorNormalizado1 = [[1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0]] // Pantera
const animalTensorNormalizado2 = [[1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]] // Urubu
const animalTensorNormalizado3 = [[0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0]] // Crocodilo
const animalTensorNormalizado4 = [[0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0]] // Arraia
const animalTensorNormalizado5 = [[0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0]]


    const animaisTeste = [
    { nome: animal1.nome, tensor: animalTensorNormalizado1 },
    { nome: animal2.nome, tensor: animalTensorNormalizado2 },
    { nome: animal3.nome, tensor: animalTensorNormalizado3 },
    { nome: animal4.nome, tensor: animalTensorNormalizado4 },
    { nome: animal5.nome, tensor: animalTensorNormalizado5 },
]


for (const animal of animaisTeste) {
    const predictions = await predict(model, animal.tensor)
    const top = predictions.sort((a, b) => b.prob - a.prob)[0]
    console.log(`${animal.nome}: ${labelsNomes[top.index]} (${(top.prob * 100).toFixed(2)}%)`)
}

//const predictions = await predict(model, animalTensorNormalizado)
//const results = predictions
//    .sort((a, b) => b.prob - a.prob)
//    .map(p => `${labelsNomes[p.index]} (${(p.prob * 100).toFixed(2)}%)`)
//    .join('\n')
//console.log(results)