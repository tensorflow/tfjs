/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * =============================================================================
 */

import * as tf from '@tensorflow/tfjs';
import * as fs from 'fs';
import * as path from 'path';
import * as rimraf from 'rimraf';
import {promisify} from 'util';

import * as tfn from '../index';

import {NodeFileSystem, nodeFileSystemRouter} from './file_system';

describe('File system IOHandler', () => {
  const mkdtemp = promisify(fs.mkdtemp);
  const mkdir = promisify(fs.mkdir);
  const readFile = promisify(fs.readFile);
  const symlink = promisify(fs.symlink);
  const writeFile = promisify(fs.writeFile);
  const rimrafPromise = promisify(rimraf);

  const modelTopology1: {} = {
    'class_name': 'Sequential',
    'keras_version': '2.1.6',
    'config': [{
      'class_name': 'Dense',
      'config': {
        'kernel_initializer': {
          'class_name': 'VarianceScaling',
          'config': {
            'distribution': 'uniform',
            'scale': 1.0,
            'seed': null,
            'mode': 'fan_avg'
          }
        },
        'name': 'dense',
        'kernel_constraint': null,
        'bias_regularizer': null,
        'bias_constraint': null,
        'dtype': 'float32',
        'activation': 'linear',
        'trainable': true,
        'kernel_regularizer': null,
        'bias_initializer': {'class_name': 'Zeros', 'config': {}},
        'units': 1,
        'batch_input_shape': [null, 3],
        'use_bias': true,
        'activity_regularizer': null
      }
    }],
    'backend': 'tensorflow'
  };
  const weightSpecs1: tf.io.WeightsManifestEntry[] = [
    {
      name: 'dense/kernel',
      shape: [3, 1],
      dtype: 'float32',
    },
    {
      name: 'dense/bias',
      shape: [1],
      dtype: 'float32',
    }
  ];
  const weightData1 = new ArrayBuffer(16);
  const trainingConfig1: tf.io.TrainingConfig = {
    loss: 'categorical_crossentropy',
    metrics: ['accuracy'],
    optimizer_config: {class_name: 'SGD', config: {learningRate: 0.1}}
  };

  let testDir: string;
  beforeEach(async () => {
    testDir = await mkdtemp('tfjs_node_fs_test');
  });

  afterEach(async () => {
    await rimrafPromise(testDir);
  });

  it('save succeeds with newly created directory', async () => {
    const t0 = new Date();
    const dir = path.join(testDir, 'save-destination');
    const handler = tf.io.getSaveHandlers(`file://${dir}`)[0];

    const saveResult = await handler.save({
      modelTopology: modelTopology1,
      weightSpecs: weightSpecs1,
      weightData: weightData1,
    });

    expect(saveResult.modelArtifactsInfo.dateSaved.getTime())
      .toBeGreaterThanOrEqual(t0.getTime());
    expect(saveResult.modelArtifactsInfo.modelTopologyType)
      .toEqual('JSON');

    const modelJSONPath = path.join(dir, 'model.json');
    const weightsBinPath = path.join(dir, 'weights.bin');
    const modelJSON = JSON.parse(await readFile(modelJSONPath, 'utf8'));
    expect(modelJSON.modelTopology).toEqual(modelTopology1);
    expect(modelJSON.weightsManifest.length).toEqual(1);
    expect(modelJSON.weightsManifest[0].paths).toEqual(['weights.bin']);
    expect(modelJSON.weightsManifest[0].weights).toEqual(weightSpecs1);

    const weightData = new Uint8Array(await readFile(weightsBinPath));
    expect(weightData.length).toEqual(16);
    weightData.forEach(value => expect(value).toEqual(0));
  });

  it('save fails if path exists as a file', async () => {
    const dir = path.join(testDir, 'save-destination');
    // Create a file at the locatin.
    await writeFile(dir, 'foo');
    const handler = tf.io.getSaveHandlers(`file://${dir}`)[0];
    await expectAsync(handler.save({
      modelTopology: modelTopology1,
      weightSpecs: weightSpecs1,
      weightData: weightData1,
    })).toBeRejectedWithError(/.*exists as a file.*directory.*/);
  });

  it('save-load round trip: one weight file', done => {
    const handler1 = tf.io.getSaveHandlers(`file://${testDir}`)[0];
    handler1
        .save({
          modelTopology: modelTopology1,
          weightSpecs: weightSpecs1,
          weightData: weightData1,
          trainingConfig: trainingConfig1,
        })
        .then(saveResult => {
          const modelJSONPath = path.join(testDir, 'model.json');
          const handler2 = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
          handler2.load()
              .then(modelArtifacts => {
                expect(modelArtifacts.modelTopology).toEqual(modelTopology1);
                expect(modelArtifacts.weightSpecs).toEqual(weightSpecs1);
                expect(modelArtifacts.trainingConfig).toEqual(trainingConfig1);

                expect(new Float32Array(tf.io.CompositeArrayBuffer.join(
                  modelArtifacts.weightData)))
                    .toEqual(new Float32Array([0, 0, 0, 0]));
                done();
              })
              .catch(err => done.fail(err.stack));
        })
        .catch(err => done.fail(err.stack));
  });

  describe('load json model', () => {
    it('load: two weight files', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];
      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest,
      };

      // Write model.json file.
      const modelJSONPath = path.join(testDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

      // Write the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');
      const weightsData2 = Buffer.from(new Float32Array([-7.7]).buffer);
      await writeFile(
          path.join(testDir, 'weights.2.bin'), weightsData2, 'binary');

      // Load the artifacts consisting of a model.json and two binary weight
      // files.
      const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
      const modelArtifacts = await handler.load();
      expect(modelArtifacts.modelTopology).toEqual(modelTopology1);
      expect(modelArtifacts.weightSpecs).toEqual([
        {
          name: 'dense/kernel',
          shape: [3, 1],
          dtype: 'float32',
        },
        {
          name: 'dense/bias',
          shape: [1],
          dtype: 'float32',
        }
      ]);
      tf.test_util.expectArraysClose(
        new Float32Array(tf.io.CompositeArrayBuffer.join(
          modelArtifacts.weightData)),
        new Float32Array([-1.1, -3.3, -3.3, -7.7]));
    });

    it('loading from nonexistent model.json path fails', done => {
      const handler =
          tf.io.getLoadHandlers(`file://${testDir}/foo/model.json`)[0];
      handler.load()
          .then(getModelArtifactsInfoForJSON => {
            done.fail(
                'Loading from nonexisting model.json path succeeded ' +
                'unexpectedly.');
          })
          .catch(err => {
            expect(err.message)
                .toMatch(/model\.json.*does not exist.*loading failed/);
            done();
          });
    });

    it('loading from missing weights path fails', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];
      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest,
      };

      // Write model.json file.
      const modelJSONPath = path.join(testDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

      // Write only first of the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');

      // Load the artifacts consisting of a model.json and two binary weight
      // files.
      const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
      await expectAsync(handler.load()).toBeRejectedWithError(
        /Weight file .*weights\.2\.bin does not exist/);
    });

    it('loads weights from subdirectory inside model directory', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [{
        paths: ['shards/weights.1.bin'],
        weights: [{
          name: 'dense/kernel',
          shape: [3, 1],
          dtype: 'float32',
        }],
      }];
      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest,
      };
      const modelJSONPath = path.join(testDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');
      await mkdir(path.join(testDir, 'shards'));
      const weightsData =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'shards', 'weights.1.bin'), weightsData,
          'binary');

      const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
      const modelArtifacts = await handler.load();
      tf.test_util.expectArraysClose(
          new Float32Array(
              tf.io.CompositeArrayBuffer.join(modelArtifacts.weightData)),
          new Float32Array([-1.1, -3.3, -3.3]));
    });

    it('rejects relative path traversal in weightsManifest', async () => {
      const modelDir = path.join(testDir, 'model');
      await mkdir(modelDir);
      const secretPath = path.join(testDir, 'secret.txt');
      await writeFile(secretPath, 'SECRET_DATA', 'utf8');

      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest: [{
          paths: ['../secret.txt'],
          weights:
              [{name: 'dense/kernel', shape: [3, 1], dtype: 'float32'}],
        }],
      };
      const modelJSONPath = path.join(modelDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

      const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
      await expectAsync(handler.load())
          .toBeRejectedWithError(/resolves outside the model directory/);
    });

    it('rejects sibling-prefix traversal in weightsManifest', async () => {
      const modelDir = path.join(testDir, 'model');
      const siblingDir = path.join(testDir, 'model-secret');
      await mkdir(modelDir);
      await mkdir(siblingDir);
      await writeFile(path.join(siblingDir, 'secret.txt'), 'SECRET', 'utf8');

      const modelJSON = {
        modelTopology: modelTopology1,
        weightsManifest: [{
          paths: ['../model-secret/secret.txt'],
          weights:
              [{name: 'dense/kernel', shape: [3, 1], dtype: 'float32'}],
        }],
      };
      const modelJSONPath = path.join(modelDir, 'model.json');
      await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

      const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
      await expectAsync(handler.load())
          .toBeRejectedWithError(/resolves outside the model directory/);
    });

    it('rejects absolute paths in weightsManifest', async () => {
      const modelJSONPath = path.join(testDir, 'model.json');
      for (const absPath of ['/etc/passwd', 'C:/secret.bin']) {
        const modelJSON = {
          modelTopology: modelTopology1,
          weightsManifest: [{
            paths: [absPath],
            weights:
                [{name: 'dense/kernel', shape: [3, 1], dtype: 'float32'}],
          }],
        };
        await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

        const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
        await expectAsync(handler.load())
            .toBeRejectedWithError(/is an absolute path/);
      }
    });

    it('rejects symlink weight path pointing outside model directory',
       async () => {
         const modelDir = path.resolve(testDir, 'model');
         await mkdir(modelDir);
         const secretPath = path.resolve(testDir, 'secret.txt');
         await writeFile(secretPath, 'SECRET_DATA', 'utf8');
         const linkPath = path.join(modelDir, 'weights.bin');
         await symlink(secretPath, linkPath);

         const modelJSON = {
           modelTopology: modelTopology1,
           weightsManifest: [{
             paths: ['weights.bin'],
             weights:
                 [{name: 'dense/kernel', shape: [3, 1], dtype: 'float32'}],
           }],
         };
         const modelJSONPath = path.join(modelDir, 'model.json');
         await writeFile(modelJSONPath, JSON.stringify(modelJSON), 'utf8');

         const handler = tf.io.getLoadHandlers(`file://${modelJSONPath}`)[0];
         await expectAsync(handler.load())
             .toBeRejectedWithError(/resolves outside the model directory/);
       });
  });

  describe('load binary model', () => {
    it('load: two weight files', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];

      // Write model.pb file.
      const modelPath = path.join(testDir, 'model.pb');
      const modelData = Buffer.from(new Uint8Array([1, 2, 3]).buffer);
      await writeFile(modelPath, modelData, 'binary');

      // Write manifest.json file
      const modelManifestJSONPath = path.join(testDir, 'manifest.json');
      await writeFile(
          modelManifestJSONPath, JSON.stringify(weightsManifest), 'utf8');

      // Write the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');
      const weightsData2 = Buffer.from(new Float32Array([-7.7]).buffer);
      await writeFile(
          path.join(testDir, 'weights.2.bin'), weightsData2, 'binary');

      // Load the artifacts consisting of a model.pb, manifest.json and two
      // binary weight files.
      const handler =
          new NodeFileSystem([`${modelPath}`, `${modelManifestJSONPath}`]);
      const modelArtifacts = await handler.load();
      tf.test_util.expectArraysClose(
        new Uint8Array(modelArtifacts.modelTopology as ArrayBuffer),
        new Uint8Array(modelData));
      expect(modelArtifacts.weightSpecs).toEqual([
        {
          name: 'dense/kernel',
          shape: [3, 1],
          dtype: 'float32',
        },
        {
          name: 'dense/bias',
          shape: [1],
          dtype: 'float32',
        }
      ]);
      tf.test_util.expectArraysClose(
        new Float32Array(tf.io.CompositeArrayBuffer.join(
          modelArtifacts.weightData)),
        new Float32Array([-1.1, -3.3, -3.3, -7.7]));
    });

    it('path length does not equal 2 fails', () => {
      expect(() => new NodeFileSystem([`${testDir}/foo/model.pb`]))
          .toThrowError(
              /file paths must have a length of 2.*actual length is 1.*/);
    });

    it('loading from nonexistent model.json path fails', done => {
      const handler = new NodeFileSystem(
          [`${testDir}/foo/model.pb`, `${testDir}/foo/manifest.json`]);
      handler.load()
          .then(getModelArtifactsInfoForJSON => {
            done.fail(
                'Loading from nonexisting model.pb path succeeded ' +
                'unexpectedly.');
          })
          .catch(err => {
            expect(err.message)
                .toMatch(/model\.pb.*does not exist.*loading failed/);
            done();
          });
    });

    it('loading from missing weights path fails', async () => {
      const weightsManifest: tf.io.WeightsManifestConfig = [
        {
          paths: ['weights.1.bin'],
          weights: [{
            name: 'dense/kernel',
            shape: [3, 1],
            dtype: 'float32',
          }],
        },

        {
          paths: ['weights.2.bin'],
          weights: [{
            name: 'dense/bias',
            shape: [1],
            dtype: 'float32',
          }]
        }
      ];

      const modelPath = path.join(testDir, 'model.pb');
      const modelData = Buffer.from(new Uint8Array([1, 2, 3]).buffer);
      await writeFile(modelPath, modelData, 'binary');

      // Write manifest.json file
      const modelManifestJSONPath = path.join(testDir, 'manifest.json');
      await writeFile(
          modelManifestJSONPath, JSON.stringify(weightsManifest), 'utf8');

      // Write only first of the two binary weights files.
      const weightsData1 =
          Buffer.from(new Float32Array([-1.1, -3.3, -3.3]).buffer);
      await writeFile(
          path.join(testDir, 'weights.1.bin'), weightsData1, 'binary');

      // Load the artifacts consisting of a model.json and two binary weight
      // files.
      const handler =
          new NodeFileSystem([`${modelPath}`, `${modelManifestJSONPath}`]);
      await expectAsync(handler.load()).toBeRejectedWithError(
        /Weight file .*weights\.2\.bin does not exist/);
    });

    it('rejects path traversal in binary manifest', async () => {
      const modelDir = path.join(testDir, 'model');
      await mkdir(modelDir);
      await writeFile(path.join(testDir, 'secret.txt'), 'SECRET', 'utf8');

      const modelPath = path.join(modelDir, 'model.pb');
      await writeFile(
          modelPath, Buffer.from(new Uint8Array([1, 2, 3]).buffer), 'binary');
      const manifestPath = path.join(modelDir, 'manifest.json');
      await writeFile(
          manifestPath,
          JSON.stringify([{
            paths: ['../secret.txt'],
            weights:
                [{name: 'dense/kernel', shape: [3, 1], dtype: 'float32'}],
          }]),
          'utf8');

      const handler = new NodeFileSystem([modelPath, manifestPath]);
      await expectAsync(handler.load())
          .toBeRejectedWithError(/resolves outside the model directory/);
    });
  });

  it('Exported file-system handler class exists', () => {
    const handler = tfn.io.fileSystem(testDir);
    expect(typeof handler.save).toEqual('function');
    expect(typeof handler.load).toEqual('function');
  });

  it('Save and load model with loss and optimizer', async () => {
    const model = tf.sequential();
    model.add(tf.layers.dense(
        {units: 1, kernelInitializer: 'zeros', inputShape: [1]}));
    model.compile({loss: 'meanSquaredError', optimizer: tf.train.adam(2.5e-2)});

    const xs = tf.tensor2d([1, 2, 3, 4], [4, 1]);
    const ys = tf.tensor2d([-1, -3, -5, -7], [4, 1]);
    await model.fit(xs, ys, {epochs: 2, shuffle: false, verbose: 0});

    const saveURL = `file://${testDir}`;
    const loadURL = `file://${testDir}/model.json`;

    await model.save(saveURL, {includeOptimizer: true});
    const model2 = await tf.loadLayersModel(loadURL);
    const optimizerConfig = model2.optimizer.getConfig();
    expect(model2.optimizer.getClassName()).toEqual('Adam');
    expect(optimizerConfig['learningRate']).toEqual(2.5e-2);

    // Test that model2 can be trained immediately, without a compile() call
    // due to the loaded optimizer and loss information.
    const history2 =
        await model2.fit(xs, ys, {epochs: 2, shuffle: false, verbose: 0});
    // The final loss value from training the model twice, 2 epochs
    // at a time, should be equal to the final loss of training the
    // model only once with 4 epochs.
    expect(history2.history.loss[1]).toBeCloseTo(18.603);
  });

  it('Save and load model with user-defined metadata', async () => {
    const model = tf.sequential();
    model.add(tf.layers.dense({units: 3, inputShape: [4]}));
    model.setUserDefinedMetadata(
        {'outputLabels': ['Label1', 'Label2', 'Label3']});

    const saveURL = `file://${testDir}`;
    const loadURL = `file://${testDir}/model.json`;

    await model.save(saveURL);
    const model2 = await tf.loadLayersModel(loadURL);
    expect(model2.getUserDefinedMetadata()).toEqual({
      'outputLabels': ['Label1', 'Label2', 'Label3']
    });
  });

  it('Compile, save with includeOptimizer: true, load and fit model',
     async () => {
       const model = tf.sequential();
       model.add(tf.layers.dense({units: 3, inputShape: [4]}));
       model.compile(
           {optimizer: 'sgd', loss: 'meanSquaredError', metrics: ['accuracy']});

       const saveURL = `file://${testDir}`;
       const loadURL = `file://${testDir}/model.json`;

       await model.save(saveURL, {includeOptimizer: true});
       const model2 = await tf.loadLayersModel(loadURL);
       expect(() => model2.fit(tf.zeros([1, 4]), tf.zeros([1, 3])))
           .not.toThrow();
     });

  describe('nodeFileSystemRouter', () => {
    it('should handle single path', () => {
      expect(nodeFileSystemRouter('file://model.json')).toBeDefined();
    });

    it('should handle multiple paths', () => {
      expect(nodeFileSystemRouter([
        'file://model.json', 'file://weights.json'
      ])).toBeDefined();
    });

    it('should return null for non file path', () => {
      expect(nodeFileSystemRouter('http://model.json')).toBeNull();
    });

    it('should return null for multiple paths with mismatched scheme', () => {
      expect(nodeFileSystemRouter([
        'file://model.json', 'http://weights.json'
      ])).toBeNull();
    });
  });
});
