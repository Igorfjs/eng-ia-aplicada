import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential();

    //Primeira camada da rede:
    //entrada de 7 posições (idade normalizada + 3 cores + 3 localizações)

    //80 neurônios = aqui coloquei tudo isso pq tem pouca base de treino
    // quanto mais neurônios, mais complexidade a rede pode aprender
    //e consequentemente, mais processamento ela vai usar.

    //A ReLu age como um filtro, ela vai deixar passar apenas os valores positivos, e vai zerar os negativos pois eles não têm serventia.
    //É como se ela deixasse somente os dados interessantes seguirem viagem na rede.
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }));

    // saída: 3 neurônios, pois temos 3 categorias a serem previstas (premium, medium, basic)
    //activation: softmax normaliza a saida em probabilidades.
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

    //compilando o modelo
    //optimizer Adam (adaptive moment estimation)
    //é um treinador pessoal moderno para redes neurais:
    //ajusta os pesos de forma eficiente e inteligente
    //aprende com o histórico de erros e acertos, e ajusta a taxa de aprendizado de forma adaptativa.
    
    //loss: categoricalCrossentropy
    //Ele compara o que o modelo "acha" (os scores de cada categoria) com a resposta certa
    //a categoria premium será sempre [1, 0, 0]
    //quanto mais distante da previsão do modelo da resposta correta maior o erro (loss)
    //exemplo clássico: classificação de imagens, recomendação, categorização de usuário
    //qualquer coisa em que a resposta certa é "apenas uma entre várias possíveis"
    model.compile({ 
        optimizer: 'adam',
        loss: 'categoricalCrossentropy', 
        metrics: ['accuracy'] 
    });

    //Treinamento do modelo
    
    await model.fit(
        inputXs,
        outputYs,
        {
            verbose: 0,     //verbose: desabilita o log interno e usa só o callback
            epochs: 100,    //quantas vezes o modelo vai ser passado no treino
            shuffle: true,  //embaralhamento dos dados para que o modelo não fique viciado nas posições fixas de cada informação
            callbacks: {
                onEpochEnd: (epoch, logs) => console.log(
                    `Época ${epoch + 1}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc?.toFixed(4) ?? logs.accuracy?.toFixed(4)}`
                )
            }
        }
    )

    return model
}

async function predict(model, pessoa){
    const tfInput = tf.tensor2d(pessoa, [1, pessoa.length])


    const pred = model.predict(tfInput)
    const predArray = await pred.array()
    return predArray[0].map((prob, index) => ({prob, index}))
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

//inputXs.print();
//outputYs.print();

//console.log('Iniciando treinamento...');
//await trainModel(inputXs, outputYs);
//console.log('Treinamento concluído.');
const model = await trainModel(inputXs, outputYs)

//quanto mais dados melhor

const pessoa = {nome: 'Igor', idade: 28, cor: 'verde', localizacao: "Curitiba"}

const pessoaTensorNormalizado = [
    0.2, // idade normalizada
    0,   // cor azul
    0,   // cor vermelho   
    1,   // cor verde
    0,   // localização SP
    0,   // lozalização RJ
    1    // localização Curitiba
]

const predictions = await predict(model, pessoaTensorNormalizado)
const results = predictions
    .sort((a, b) => b.prob - a.prob)
    .map(p => `${labelsNomes[p.index]} (${(p.prob * 100).toFixed(2)}%)`)
    .join('\n')
console.log(results)